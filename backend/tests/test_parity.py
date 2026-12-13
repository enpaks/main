"""Backtest-vs-live/replay parity checks over a fixed 30-day window starting 2026-08-01T00:00:00Z."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.config import AUG_2026_UTC_MS, TIMEFRAME_MS, get_contract
from backend.engine.analogues import AnalogueMatcher
from backend.engine.cone import build_forecast_cone
from backend.engine.indicators import compute_daily_scale_invariant_features
from backend.engine.simulator import SimPosition, evaluate_substep_fills, generate_synthetic_history
from backend.storage.duckdb_repo import DuckDbRepo
from backend.storage.parquet_store import ParquetStore


def test_batch_duckdb_vs_bar_by_bar_replay_parity(tmp_path: Path) -> None:
    """Assert identical top-200 analogueId sets and <= 1e-9 quantile parity over a 30-day window."""
    contract = get_contract("BTCUSD")
    end_30d_ms = AUG_2026_UTC_MS + 30 * TIMEFRAME_MS["1d"]
    hist = generate_synthetic_history(
        contract,
        seed=20260801,
        daily_bars=1500,
        intraday_15m_bars=48,
        end_utc_ms=end_30d_ms,
    )
    full_daily = hist["1d"]

    # Batch DuckDB storage path
    batch_store = ParquetStore(tmp_path / "batch_parquet")
    batch_store.write_bars(full_daily.to_dict(orient="records"))
    batch_repo = DuckDbRepo(tmp_path / "batch_parquet")
    batch_df = batch_repo.query_bars(contract.symbol, "1d")

    # Bar-by-bar replay ingestion over the final 30-day window starting 2026-08-01T00:00:00Z
    replay_store = ParquetStore(tmp_path / "replay_parquet")
    base_history = full_daily[full_daily["utcTsMs"] < AUG_2026_UTC_MS]
    window_30d = full_daily[full_daily["utcTsMs"] >= AUG_2026_UTC_MS]
    assert len(window_30d) >= 30

    replay_store.write_bars(base_history.to_dict(orient="records"))
    replay_repo = DuckDbRepo(tmp_path / "replay_parquet")
    matcher = AnalogueMatcher(window_len=20, horizon_len=5, top_k=200)

    # Evaluate selected checkpoints across the 30-day window (start, mid, end)
    window_records = window_30d.to_dict(orient="records")
    checkpoints = {0, 14, len(window_records) - 1}

    for step_idx, bar in enumerate(window_records):
        replay_store.write_bars([bar])
        if step_idx not in checkpoints:
            continue

        replay_df = replay_repo.query_bars(contract.symbol, "1d")
        batch_slice = batch_df[batch_df["utcTsMs"] <= bar["utcTsMs"]].reset_index(drop=True)

        # Normalized features agreement within 1e-9
        f_batch = compute_daily_scale_invariant_features(batch_slice, tick_size=contract.tickSize)
        f_replay = compute_daily_scale_invariant_features(replay_df, tick_size=contract.tickSize)
        for col in ("r_norm", "range_pos", "rel_vol", "sigma_trailing"):
            np.testing.assert_allclose(
                f_batch[col].to_numpy(),
                f_replay[col].to_numpy(),
                rtol=0.0,
                atol=1e-9,
            )

        # Identical top-200 analogueId sets and <= 1e-9 quantile agreement
        st_batch = matcher.match(batch_slice, contract.symbol, tick_size=contract.tickSize)
        st_replay = matcher.match(replay_df, contract.symbol, tick_size=contract.tickSize)
        assert [a["analogueId"] for a in st_batch.active] == [a["analogueId"] for a in st_replay.active]
        assert len(st_replay.active) == 200

        cone_b = build_forecast_cone(st_batch, timeframe="1d")
        cone_r = build_forecast_cone(st_replay, timeframe="1d")
        for qk in ("p05", "p25", "p50", "p75", "p95"):
            np.testing.assert_allclose(
                cone_b["quantiles"][qk],
                cone_r["quantiles"][qk],
                rtol=0.0,
                atol=1e-9,
            )


def test_substep_sl_tp_fill_timestamp_parity_x1_vs_x100() -> None:
    """Verify identical SL/TP fill timestamps under fixed sub-step [subLow, subHigh] rules."""
    contract = get_contract("BTCUSD")
    substeps = [
        (AUG_2026_UTC_MS + i * 1000, 108400.0 + i * 5.0, 108480.0 + i * 5.0, 108450.0 + i * 5.0)
        for i in range(100)
    ]
    # Inject a brief flash wick on sub-step 37 that breaches SL even though final tick 99 recovers
    ts_37 = AUG_2026_UTC_MS + 37 * 1000
    substeps[37] = (ts_37, 107900.0, 108500.0, 108480.0)

    def _run_sequence(chunk_size: int):
        positions = [
            SimPosition(
                positionId="P1",
                symbol="BTCUSD",
                side="LONG",
                qty=0.5,
                entryPrice=108450.0,
                markPrice=108450.0,
                openedUtcTsMs=AUG_2026_UTC_MS,
                stopLoss=108000.0,
                takeProfit=109500.0,
            )
        ]
        fills = []
        for start in range(0, len(substeps), chunk_size):
            for ts, lo, hi, cl in substeps[start : start + chunk_size]:
                positions, closed = evaluate_substep_fills(
                    positions,
                    contract=contract,
                    sub_low=lo,
                    sub_high=hi,
                    sub_close=cl,
                    sub_utc_ts_ms=ts,
                )
                fills.extend(closed)
        return fills

    fills_x1 = _run_sequence(1)
    fills_x100 = _run_sequence(100)
    assert len(fills_x1) == 1
    assert fills_x1 == fills_x100
    assert fills_x1[0]["exitReason"] == "SL"
    assert fills_x1[0]["closedUtcTsMs"] == ts_37
