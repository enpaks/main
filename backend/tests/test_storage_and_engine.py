"""Storage deduplication, raw NDJSON recovery, R2 sync, AI divergence & Friday Champion/Challenger tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import AUG_2026_UTC_MS, R2Config, get_contract
from backend.engine.ai_analyzer import validate_and_reconcile_ai_output
from backend.engine.champion_challenger import StrategyConfig, run_friday_champion_challenger
from backend.engine.simulator import generate_synthetic_history
from backend.ingestion.raw_logger import RawWireLogger
from backend.ingestion.scheduler import next_15m_close_trigger_utc
from backend.storage.duckdb_repo import DuckDbRepo
from backend.storage.parquet_store import ParquetStore
from backend.storage.r2_sync import R2SyncManager


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[(bucket, key)])

    def get_paginator(self, _name: str):
        parent = self

        class _Pag:
            def paginate(self, Bucket: str, Prefix: str):
                contents = [
                    {"Key": k}
                    for (b, k) in parent.objects.keys()
                    if b == Bucket and k.startswith(Prefix)
                ]
                return [{"Contents": contents}]

        return _Pag()


def test_dedup_raw_logger_and_r2_sync(tmp_path: Path) -> None:
    """Ingesting duplicate (symbol, timeframe, utcTsMs) yields 1 DuckDB row while preserving raw NDJSON & R2 upload."""
    raw_logger = RawWireLogger(tmp_path / "raw")
    store = ParquetStore(tmp_path / "parquet")
    repo = DuckDbRepo(tmp_path / "parquet")

    bar_v1 = {
        "symbol": "BTCUSD",
        "timeframe": "15m",
        "utcTsMs": AUG_2026_UTC_MS,
        "open": 108400.0,
        "high": 108550.0,
        "low": 108350.0,
        "close": 108500.0,
        "volume": 12.5,
        "source": "sim_prng",
    }
    bar_v2_dup = dict(bar_v1, close=108520.0, volume=14.0)
    bar_invalid = dict(bar_v1, utcTsMs=AUG_2026_UTC_MS + 900_000, low=109000.0, high=108000.0)

    raw_path = raw_logger.append(bar_v1, source="sim_prng", utc_ts_ms=bar_v1["utcTsMs"])
    raw_logger.append(bar_v2_dup, source="sim_prng", utc_ts_ms=bar_v2_dup["utcTsMs"])

    report = store.write_bars([bar_v1, bar_v2_dup, bar_invalid])
    assert report.accepted == 2
    assert report.rejected == 1
    assert report.deduplicated == 1
    assert repo.count_bars("BTCUSD", "15m") == 1
    latest = repo.latest_bar("BTCUSD", "15m")
    assert latest is not None and latest["close"] == 108520.0
    assert len(list(raw_logger.iter_lines(raw_path))) == 2

    # Verify R2 upload and hydration round-trip
    fake_s3 = _FakeS3Client()
    r2_cfg = R2Config(bucket_name="intergestic-data")
    r2 = R2SyncManager(r2_cfg, tmp_path, s3_client=fake_s3)
    uploaded = r2.sync_all_local()
    assert any(k.startswith("raw/") for k in uploaded)
    assert any(k.startswith("parquet/") for k in uploaded)

    # Hydrate into a fresh empty directory (simulating Render Free container restart)
    fresh_dir = tmp_path / "fresh_container"
    r2_fresh = R2SyncManager(r2_cfg, fresh_dir, s3_client=fake_s3)
    dl_count = r2_fresh.hydrate_from_r2()
    assert dl_count == len(uploaded)
    assert DuckDbRepo(fresh_dir / "parquet").count_bars("BTCUSD", "15m") == 1


def test_15m_scheduler_utc_grace_buffer() -> None:
    # At exact 00:00:00 UTC -> fires at 00:00:03 UTC (+3s buffer)
    assert next_15m_close_trigger_utc(AUG_2026_UTC_MS, buffer_sec=3) == AUG_2026_UTC_MS + 3000
    # At 00:00:04 UTC -> next trigger is 00:15:03 UTC
    assert next_15m_close_trigger_utc(AUG_2026_UTC_MS + 4000, buffer_sec=3) == AUG_2026_UTC_MS + 15 * 60 * 1000 + 3000


def test_ai_analyzer_conflict_downgrade_and_friday_evaluator(tmp_path: Path) -> None:
    contract = get_contract("BTCUSD")
    cone_bearish = {
        "symbol": "BTCUSD",
        "timeframe": "1d",
        "asOfUtcTsMs": AUG_2026_UTC_MS,
        "horizonBars": 5,
        "confidenceScore": 72,
        "empiricalCoverage90": 0.90,
        "conformalAdjusted": False,
        "analogueCount": 200,
        "quantiles": {
            "p05": [103000.0] * 5,
            "p25": [105000.0] * 5,
            "p50": [106500.0] * 5,  # Below current close 108450 -> bearish cone
            "p75": [108000.0] * 5,
            "p95": [110000.0] * 5,
        },
    }
    raw_ai_long = {
        "requestId": "req-1",
        "asOfUtcTsMs": AUG_2026_UTC_MS,
        "stance": "LONG",
        "setupGrade": "A",
        "suggestedEntry": 108450.0,
        "suggestedStopLoss": 106000.0,
        "suggestedTakeProfit": 112000.0,
        "rationaleBullets": ["Bullish breakout claim"],
        "conflictFlags": [],
    }
    reconciled, ok = validate_and_reconcile_ai_output(
        raw_output=raw_ai_long,
        expected_request_id="req-1",
        contract=contract,
        forecast_cone=cone_bearish,
        current_close=108450.0,
        now_utc_ts_ms=AUG_2026_UTC_MS,
    )
    assert ok is True
    assert reconciled["stance"] == "STAND_ASIDE"
    assert "CONE_AI_DIVERGENCE" in reconciled["conflictFlags"]

    # Friday Champion vs Challenger evaluator with single hyperparameter delta
    daily_df = generate_synthetic_history(contract, seed=20260801, daily_bars=320)["1d"]
    champ = StrategyConfig(name="champ", temperature=0.75)
    chall = StrategyConfig(name="chall", temperature=0.60)
    rep = run_friday_champion_challenger(
        daily_df=daily_df,
        contract=contract,
        champion=champ,
        challenger=chall,
        num_blocks=4,
        reports_dir=tmp_path / "reports",
        as_of_utc_ms=AUG_2026_UTC_MS,
    )
    assert rep["singleHyperparameterConstraintMet"] is True
    assert rep["changedHyperparameters"] == ["temperature"]
    assert len(rep["blocks"]) == 4
    assert Path(str(rep["reportPath"])).exists()


def test_fastapi_endpoints_and_websocket() -> None:
    from backend.app import app

    with TestClient(app) as client:
        r_health = client.get("/healthz")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_contracts = client.get("/api/contracts")
        assert r_contracts.status_code == 200
        syms = {c["symbol"] for c in r_contracts.json()["contracts"]}
        assert syms == {"BTCUSD", "BTC_PERP"}

        r_cone = client.get("/api/cone/BTCUSD")
        assert r_cone.status_code == 200
        assert r_cone.json()["cone"]["analogueCount"] > 0

        r_ai = client.post("/api/ai/analyze", json={"symbol": "BTCUSD", "activeShockTags": []})
        assert r_ai.status_code == 200
        assert r_ai.json()["output"]["stance"] in ("LONG", "SHORT", "STAND_ASIDE")
        assert "diagnostics" in r_ai.json()
        assert len(r_ai.json()["diagnostics"]["pillars"]) == 6

        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "INTERGESTIC" in r_html.text

        with client.websocket_connect("/ws/terminal") as ws:
            first_msg = ws.receive_json()
            assert first_msg["type"] == "health_status"


def test_ai_analyzer_dynamic_long_short_stand_aside_and_diagnostics() -> None:
    import jsonschema
    from fastapi.testclient import TestClient

    from backend.app import app
    from backend.config import load_shared_schema

    schema = load_shared_schema()
    ai_out_schema = {"$schema": schema["$schema"], "$defs": schema["$defs"], "$ref": "#/$defs/AiAnalyzerOutput"}

    with TestClient(app) as client:
        # 1. Strong bullish market -> LONG with SL < Entry < TP
        bull_resp = client.post(
            "/api/ai/analyze",
            json={
                "symbol": "BTCUSD",
                "timeframe": "15m",
                "simClockUtcMs": AUG_2026_UTC_MS,
                "activeShockTags": [],
                "liveMarket": {
                    "close": 108500.0,
                    "atr1d": 1200.0,
                    "vwap": 107600.0,
                    "cvdDelta": 42.0,
                    "cvdSlope": 28.0,
                    "structureEvent": "BOS_BULL",
                    "rsi14": 60.0,
                    "emaFast": 108350.0,
                    "emaSlow": 107900.0,
                    "priceChangePct": 0.8,
                    "weeklyRegime": {"trend": "UPTREND", "volBucket": "NORMAL_VOL"},
                    "forecastCone": {
                        "symbol": "BTCUSD",
                        "timeframe": "1d",
                        "asOfUtcTsMs": AUG_2026_UTC_MS,
                        "horizonBars": 5,
                        "confidenceScore": 84,
                        "empiricalCoverage90": 0.90,
                        "conformalAdjusted": False,
                        "analogueCount": 200,
                        "quantiles": {
                            "p05": [105800.0] * 5,
                            "p25": [107600.0] * 5,
                            "p50": [110100.0] * 5,
                            "p75": [112400.0] * 5,
                            "p95": [114800.0] * 5,
                        },
                    },
                    "orderBook": {
                        "bidDepthNear": 68.0,
                        "askDepthNear": 18.0,
                        "imbalanceRatio": 0.58,
                        "nearestBidWall": {"price": 107950.0, "size": 32.0, "type": "INST"},
                        "nearestAskWall": {"price": 111800.0, "size": 21.0, "type": "INST"},
                        "recentSellAbsorption": 3,
                        "recentBuyAbsorption": 0,
                        "spoofPulls": 0,
                    },
                },
            },
        )
        assert bull_resp.status_code == 200
        bull_data = bull_resp.json()
        jsonschema.validate(instance=bull_data["output"], schema=ai_out_schema)
        assert bull_data["output"]["stance"] == "LONG"
        assert bull_data["output"]["suggestedStopLoss"] < bull_data["output"]["suggestedEntry"] < bull_data["output"]["suggestedTakeProfit"]
        assert bull_data["diagnostics"]["compositeScore"] > 0
        assert len(bull_data["diagnostics"]["pillars"]) == 6

        # 2. Strong bearish market -> SHORT with TP < Entry < SL
        bear_resp = client.post(
            "/api/ai/analyze",
            json={
                "symbol": "BTC_PERP",
                "timeframe": "1h",
                "simClockUtcMs": AUG_2026_UTC_MS,
                "activeShockTags": [],
                "liveMarket": {
                    "close": 108500.0,
                    "atr1d": 1200.0,
                    "vwap": 109400.0,
                    "cvdDelta": -48.0,
                    "cvdSlope": -31.0,
                    "structureEvent": "BOS_BEAR",
                    "rsi14": 38.0,
                    "emaFast": 108650.0,
                    "emaSlow": 109200.0,
                    "priceChangePct": -0.9,
                    "weeklyRegime": {"trend": "DOWNTREND", "volBucket": "HIGH_VOL"},
                    "forecastCone": {
                        "symbol": "BTC_PERP",
                        "timeframe": "1d",
                        "asOfUtcTsMs": AUG_2026_UTC_MS,
                        "horizonBars": 5,
                        "confidenceScore": 82,
                        "empiricalCoverage90": 0.90,
                        "conformalAdjusted": False,
                        "analogueCount": 200,
                        "quantiles": {
                            "p05": [103200.0] * 5,
                            "p25": [105200.0] * 5,
                            "p50": [106900.0] * 5,
                            "p75": [109200.0] * 5,
                            "p95": [111000.0] * 5,
                        },
                    },
                    "orderBook": {
                        "bidDepthNear": 16.0,
                        "askDepthNear": 74.0,
                        "imbalanceRatio": -0.64,
                        "nearestBidWall": {"price": 105400.0, "size": 19.0, "type": "INST"},
                        "nearestAskWall": {"price": 109100.0, "size": 34.0, "type": "INST"},
                        "recentSellAbsorption": 0,
                        "recentBuyAbsorption": 3,
                        "spoofPulls": 1,
                    },
                },
            },
        )
        assert bear_resp.status_code == 200
        bear_data = bear_resp.json()
        jsonschema.validate(instance=bear_data["output"], schema=ai_out_schema)
        assert bear_data["output"]["stance"] == "SHORT"
        assert bear_data["output"]["suggestedTakeProfit"] < bear_data["output"]["suggestedEntry"] < bear_data["output"]["suggestedStopLoss"]
        assert bear_data["diagnostics"]["compositeScore"] < 0
        assert len(bear_data["diagnostics"]["pillars"]) == 6

        # 3. Conflicted & overbought market -> STAND_ASIDE with conflict flags
        conf_resp = client.post(
            "/api/ai/analyze",
            json={
                "symbol": "BTCUSD",
                "timeframe": "15m",
                "simClockUtcMs": AUG_2026_UTC_MS,
                "activeShockTags": [],
                "liveMarket": {
                    "close": 108500.0,
                    "atr1d": 1200.0,
                    "vwap": 108300.0,
                    "cvdDelta": -12.0,
                    "cvdSlope": -16.0,
                    "structureEvent": "NONE",
                    "rsi14": 82.0,
                    "emaFast": 108600.0,
                    "emaSlow": 108200.0,
                    "priceChangePct": 0.6,
                    "weeklyRegime": {"trend": "RANGE", "volBucket": "NORMAL_VOL"},
                    "forecastCone": {
                        "symbol": "BTCUSD",
                        "timeframe": "1d",
                        "asOfUtcTsMs": AUG_2026_UTC_MS,
                        "horizonBars": 5,
                        "confidenceScore": 66,
                        "empiricalCoverage90": 0.90,
                        "conformalAdjusted": False,
                        "analogueCount": 200,
                        "quantiles": {
                            "p05": [106500.0] * 5,
                            "p25": [107500.0] * 5,
                            "p50": [108900.0] * 5,
                            "p75": [109800.0] * 5,
                            "p95": [111000.0] * 5,
                        },
                    },
                    "orderBook": {
                        "bidDepthNear": 32.0,
                        "askDepthNear": 42.0,
                        "imbalanceRatio": -0.14,
                        "nearestBidWall": {"price": 107200.0, "size": 15.0, "type": "INST"},
                        "nearestAskWall": {"price": 108750.0, "size": 28.0, "type": "INST"},
                        "recentSellAbsorption": 0,
                        "recentBuyAbsorption": 2,
                        "spoofPulls": 0,
                    },
                },
            },
        )
        assert conf_resp.status_code == 200
        conf_data = conf_resp.json()
        jsonschema.validate(instance=conf_data["output"], schema=ai_out_schema)
        assert conf_data["output"]["stance"] == "STAND_ASIDE"
        assert "RSI_OVERBOUGHT" in conf_data["output"]["conflictFlags"]
        assert "BEARISH_CVD_DIVERGENCE" in conf_data["output"]["conflictFlags"]

