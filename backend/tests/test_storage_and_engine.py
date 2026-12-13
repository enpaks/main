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

        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "INTERGESTIC" in r_html.text

        with client.websocket_connect("/ws/terminal") as ws:
            first_msg = ws.receive_json()
            assert first_msg["type"] == "health_status"
