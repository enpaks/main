"""Probability cone builder, rolling 90% empirical coverage tracker, conformal calibration & trade signal rules."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from backend.config import ContractSpec
from backend.engine.analogues import AnalogueMatchState

QUANTILE_LEVELS: Tuple[Tuple[str, float], ...] = (
    ("p05", 0.05),
    ("p25", 0.25),
    ("p50", 0.50),
    ("p75", 0.75),
    ("p95", 0.95),
)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute exact weighted quantile for q in [0, 1]."""
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    order = np.argsort(values)
    sorted_vals = values[order]
    sorted_w = np.maximum(weights[order], 0.0)
    total = float(np.sum(sorted_w))
    if total <= 0.0:
        return float(np.quantile(sorted_vals, q))
    cdf = np.cumsum(sorted_w) / total
    # Center-adjusted cumulative weights for unbiased interpolation
    cdf_mid = (np.cumsum(sorted_w) - 0.5 * sorted_w) / total
    return float(np.interp(q, cdf_mid, sorted_vals))


@dataclass
class CoverageTracker:
    """Tracks rolling 60-sample empirical 90% coverage and nonconformity scores for conformal widening."""

    window_size: int = 60
    hits: Deque[int] = field(default_factory=lambda: deque(maxlen=60))
    nonconformity_ratios: Deque[float] = field(default_factory=lambda: deque(maxlen=60))

    def record_outcome(self, realized_close: float, p05: float, p50: float, p95: float) -> None:
        hit = 1 if (p05 <= realized_close <= p95) else 0
        self.hits.append(hit)
        half_width = max((p95 - p05) / 2.0, 1e-9)
        ratio = abs(realized_close - p50) / half_width
        self.nonconformity_ratios.append(float(ratio))

    @property
    def sample_count(self) -> int:
        return len(self.hits)

    @property
    def empirical_coverage_90(self) -> float:
        if not self.hits:
            return 0.90
        return float(sum(self.hits) / len(self.hits))

    def conformal_scale(self) -> Tuple[float, bool]:
        """Apply conformal widening if sample_count >= 20 and empiricalCoverage90 < 0.82."""
        if self.sample_count >= 20 and self.empirical_coverage_90 < 0.82:
            scores = np.array(self.nonconformity_ratios, dtype=np.float64)
            q90 = float(np.quantile(scores, 0.90))
            return max(1.05, q90), True
        return 1.0, False


def build_forecast_cone(
    state: AnalogueMatchState,
    *,
    timeframe: str = "1d",
    coverage_tracker: Optional[CoverageTracker] = None,
) -> Dict[str, object]:
    """Build ForecastConePayload with monotonic quantiles (p05 <= p25 <= p50 <= p75 <= p95)."""
    horizon = state.horizon_len
    analogue_count = len(state.active)
    emp_cov = coverage_tracker.empirical_coverage_90 if coverage_tracker is not None else 0.90
    q_scale, conformal_adjusted = (
        coverage_tracker.conformal_scale() if coverage_tracker is not None else (1.0, False)
    )

    quantiles: Dict[str, List[float]] = {k: [] for k, _ in QUANTILE_LEVELS}

    if analogue_count == 0:
        for _ in range(horizon):
            for key, _ in QUANTILE_LEVELS:
                quantiles[key].append(float(state.anchor_close))
        directional_agreement = 0.0
    else:
        weights = np.array([float(a["weight"]) for a in state.active], dtype=np.float64)
        paths = np.array([a["projectedPath"][:horizon] for a in state.active], dtype=np.float64)

        for h in range(horizon):
            norm_vals = paths[:, h]
            price_vals = state.anchor_close * np.exp(norm_vals * state.sigma_trailing)
            step_q = {key: weighted_quantile(price_vals, weights, lvl) for key, lvl in QUANTILE_LEVELS}

            if conformal_adjusted and q_scale > 1.0:
                med = step_q["p50"]
                for key in ("p05", "p25", "p75", "p95"):
                    step_q[key] = med + (step_q[key] - med) * q_scale

            # Enforce strict non-crossing monotonicity p05 <= p25 <= p50 <= p75 <= p95
            ordered = [step_q["p05"], step_q["p25"], step_q["p50"], step_q["p75"], step_q["p95"]]
            for idx in range(1, len(ordered)):
                if ordered[idx] < ordered[idx - 1]:
                    ordered[idx] = ordered[idx - 1]
            for (key, _), val in zip(QUANTILE_LEVELS, ordered):
                quantiles[key].append(float(val))

        terminal_vals = paths[:, horizon - 1]
        pos_w = float(np.sum(weights[terminal_vals > 0]))
        neg_w = float(np.sum(weights[terminal_vals < 0]))
        tot_w = max(float(np.sum(weights)), 1e-12)
        directional_agreement = max(pos_w, neg_w) / tot_w

    raw_conf = round(
        100.0
        * (
            0.40 * directional_agreement
            + 0.30 * min(1.0, analogue_count / 200.0)
            + 0.30 * max(0.0, 1.0 - abs(emp_cov - 0.90) / 0.25)
        )
    )
    confidence_score = max(0, min(100, int(raw_conf)))

    return {
        "symbol": state.symbol,
        "timeframe": timeframe,
        "asOfUtcTsMs": int(state.as_of_utc_ts_ms),
        "horizonBars": horizon,
        "confidenceScore": confidence_score,
        "empiricalCoverage90": round(float(emp_cov), 6),
        "conformalAdjusted": bool(conformal_adjusted),
        "analogueCount": analogue_count,
        "quantiles": quantiles,
    }


def evaluate_trade_signal(
    *,
    contract: ContractSpec,
    lock_reason: str,
    weekly_trend: str,
    cone: Dict[str, object],
    intraday_summary: Dict[str, object],
    min_confidence: int = 65,
    min_edge_atr: float = 0.25,
    counter_trend_override: bool = False,
) -> Dict[str, object]:
    """Evaluate Section 2.4 LONG/SHORT/STAND_ASIDE eligibility and snapped SL/TP levels."""
    entry = float(intraday_summary.get("close", 0.0))
    atr_1d = max(float(intraday_summary.get("atr1d", 0.0)), contract.tickSize)
    vwap = float(intraday_summary.get("vwap", entry))
    structure = str(intraday_summary.get("structureEvent", "NONE"))
    confidence = float(cone.get("confidenceScore", 0))
    q = cone["quantiles"]  # type: ignore[index]
    p05_h = float(q["p05"][-1])
    p25_h = float(q["p25"][-1])
    p50_h = float(q["p50"][-1])
    p75_h = float(q["p75"][-1])
    p95_h = float(q["p95"][-1])

    if lock_reason != "NONE" or confidence < min_confidence:
        return {
            "stance": "STAND_ASIDE",
            "reason": f"Gated by lockReason={lock_reason} or confidence={confidence}",
            "suggestedEntry": contract.snap_price(entry),
            "suggestedStopLoss": None,
            "suggestedTakeProfit": None,
        }

    bullish_structure = structure in ("BOS_BULL", "CHOCH_BULL") or entry > vwap
    bearish_structure = structure in ("BOS_BEAR", "CHOCH_BEAR") or entry < vwap

    long_ok = (
        (weekly_trend != "DOWNTREND" or counter_trend_override)
        and p50_h > entry + min_edge_atr * atr_1d
        and (p75_h - entry) > 1.3 * max(entry - p25_h, 1e-9)
        and bullish_structure
    )
    short_ok = (
        (weekly_trend != "UPTREND" or counter_trend_override)
        and p50_h < entry - min_edge_atr * atr_1d
        and (entry - p25_h) > 1.3 * max(p75_h - entry, 1e-9)
        and bearish_structure
    )

    if long_ok:
        sl = contract.snap_price(min(p05_h, entry - contract.tickSize * 2))
        tp = contract.snap_price(max(p75_h, entry + contract.tickSize * 2))
        return {
            "stance": "LONG",
            "reason": "Cone positive skew + weekly regime + 15m bullish confirmation",
            "suggestedEntry": contract.snap_price(entry),
            "suggestedStopLoss": sl,
            "suggestedTakeProfit": tp,
        }

    if short_ok:
        sl = contract.snap_price(max(p95_h, entry + contract.tickSize * 2))
        tp = contract.snap_price(min(p25_h, entry - contract.tickSize * 2))
        return {
            "stance": "SHORT",
            "reason": "Cone negative skew + weekly regime + 15m bearish confirmation",
            "suggestedEntry": contract.snap_price(entry),
            "suggestedStopLoss": sl,
            "suggestedTakeProfit": tp,
        }

    return {
        "stance": "STAND_ASIDE",
        "reason": "Insufficient cone skew/edge or intraday confirmation",
        "suggestedEntry": contract.snap_price(entry),
        "suggestedStopLoss": None,
        "suggestedTakeProfit": None,
    }


def check_early_invalidation(
    *,
    position_side: str,
    last_two_15m_closes: List[float],
    cone_p50_current: float,
    confidence_score: float,
    high_severity_macro_reversal: bool = False,
) -> bool:
    """Early invalidation if 2 consecutive 15m closes breach cone median AND confidence < 45, or macro reversal."""
    if high_severity_macro_reversal:
        return True
    if len(last_two_15m_closes) < 2 or confidence_score >= 45:
        return False
    c1, c2 = last_two_15m_closes[-2], last_two_15m_closes[-1]
    if position_side == "LONG":
        return c1 < cone_p50_current and c2 < cone_p50_current
    if position_side == "SHORT":
        return c1 > cone_p50_current and c2 > cone_p50_current
    return False
