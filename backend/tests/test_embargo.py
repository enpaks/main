"""Zero-overlap analogue embargo purge, monotonic quantiles, online weight update & conformal calibration tests."""

from __future__ import annotations

import math

from backend.config import AUG_2026_UTC_MS, get_contract
from backend.engine.analogues import AnalogueMatcher
from backend.engine.cone import CoverageTracker, build_forecast_cone
from backend.engine.simulator import generate_synthetic_history


def test_zero_overlap_embargo_and_spacing_and_monotonic_quantiles() -> None:
    contract = get_contract("BTCUSD")
    hist = generate_synthetic_history(
        contract,
        seed=20260801,
        daily_bars=1400,
        intraday_15m_bars=48,
        end_utc_ms=AUG_2026_UTC_MS,
    )
    daily_df = hist["1d"]

    window_len = 20
    horizon_len = 5
    matcher = AnalogueMatcher(window_len=window_len, horizon_len=horizon_len, top_k=200)
    state = matcher.match(daily_df, contract.symbol, tick_size=contract.tickSize)

    assert len(state.active) == 200
    t_now = state.as_of_idx
    embargo = window_len + horizon_len
    min_gap = max(5, window_len // 4)

    # Assert ZERO pairs violate embargo abs(t_analogue - t_now) >= window_len + horizon_len
    anchors = [int(a["anchorIdx"]) for a in state.active]
    for idx in anchors:
        assert abs(idx - t_now) >= embargo

    # Assert non-overlapping minimum spacing between every pair of selected analogues
    sorted_anchors = sorted(anchors)
    for a, b in zip(sorted_anchors, sorted_anchors[1:]):
        assert (b - a) >= min_gap

    # Assert weights sum to 1.0
    assert math.isclose(sum(a["weight"] for a in state.active), 1.0, rel_tol=1e-9, abs_tol=1e-9)

    # Assert monotonic quantiles p05 <= p25 <= p50 <= p75 <= p95 at every step h in 1..horizonBars
    cone = build_forecast_cone(state, timeframe="1d")
    q = cone["quantiles"]
    assert cone["horizonBars"] == horizon_len
    assert cone["analogueCount"] == 200
    assert 0 <= cone["confidenceScore"] <= 100
    for h in range(horizon_len):
        assert q["p05"][h] <= q["p25"][h] <= q["p50"][h] <= q["p75"][h] <= q["p95"][h]


def test_online_weight_update_and_conformal_widening() -> None:
    contract = get_contract("BTCUSD")
    daily_df = generate_synthetic_history(contract, seed=20260801, daily_bars=1200)["1d"]
    matcher = AnalogueMatcher(window_len=20, horizon_len=5, top_k=200)
    state = matcher.match(daily_df, contract.symbol, tick_size=contract.tickSize)

    # Apply strong positive return bar update
    matcher.update_on_closed_bar(state, delta_r_norm=1.25, sigma_bar=1.0)
    statuses = {a["status"] for a in state.active}
    assert "confirmed" in statuses or "rejected" in statuses
    assert math.isclose(sum(a["weight"] for a in state.active), 1.0, rel_tol=1e-9, abs_tol=1e-9)

    # Trigger conformal widening with >= 20 samples and coverage < 0.82
    tracker = CoverageTracker(window_size=60)
    for i in range(25):
        # 15 inside, 10 outside -> empiricalCoverage90 = 0.60 < 0.82
        realized = 108500.0 if i < 15 else 116000.0
        tracker.record_outcome(realized, p05=105000.0, p50=108500.0, p95=112000.0)

    cone_plain = build_forecast_cone(state, timeframe="1d")
    cone_widened = build_forecast_cone(state, timeframe="1d", coverage_tracker=tracker)
    assert cone_widened["conformalAdjusted"] is True
    assert cone_widened["empiricalCoverage90"] < 0.82
    # Outer band must widen after conformal adjustment
    plain_width = cone_plain["quantiles"]["p95"][-1] - cone_plain["quantiles"]["p05"][-1]
    wide_width = cone_widened["quantiles"]["p95"][-1] - cone_widened["quantiles"]["p05"][-1]
    assert wide_width > plain_width
