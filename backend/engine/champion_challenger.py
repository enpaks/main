"""Friday Champion vs. Challenger walk-forward probabilistic evaluator (Section 2.5)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.config import ContractSpec
from backend.engine.analogues import AnalogueMatcher
from backend.engine.cone import QUANTILE_LEVELS, CoverageTracker, build_forecast_cone


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    window_len: int = 20
    horizon_len: int = 5
    top_k: int = 200
    temperature: float = 0.75
    min_confidence: int = 65
    min_edge_atr: float = 0.25

    def diff_hyperparams(self, other: "StrategyConfig") -> List[str]:
        fields = ("window_len", "horizon_len", "top_k", "temperature", "min_confidence", "min_edge_atr")
        return [f for f in fields if getattr(self, f) != getattr(other, f)]


def pinball_loss(y_true: float, y_pred: float, q: float) -> float:
    diff = y_true - y_pred
    return max(q * diff, (q - 1.0) * diff)


def evaluate_config_on_block(
    daily_df: pd.DataFrame,
    contract: ContractSpec,
    cfg: StrategyConfig,
    eval_indices: List[int],
    spread_ticks: float = 1.0,
    slippage_ticks: float = 1.0,
) -> Dict[str, float]:
    """Run walk-forward evaluation on a contiguous non-overlapping block of daily bar indices."""
    matcher = AnalogueMatcher(
        window_len=cfg.window_len,
        horizon_len=cfg.horizon_len,
        top_k=cfg.top_k,
        temperature=cfg.temperature,
    )
    tracker = CoverageTracker(window_size=60)
    closes = daily_df["close"].to_numpy(dtype=np.float64)
    n = len(daily_df)

    pinball_losses: List[float] = []
    crps_values: List[float] = []
    trade_pnls: List[float] = []
    cost_per_trade = (spread_ticks + slippage_ticks) * contract.tickSize

    for idx in eval_indices:
        if idx < matcher.window_len + matcher.embargo_bars or idx + cfg.horizon_len >= n:
            continue
        state = matcher.match(daily_df, contract.symbol, as_of_idx=idx, tick_size=contract.tickSize)
        if not state.active:
            continue
        cone = build_forecast_cone(state, timeframe="1d", coverage_tracker=tracker)
        q = cone["quantiles"]  # type: ignore[index]
        y_true = float(closes[idx + cfg.horizon_len])
        entry = float(closes[idx])

        # Normalized quantile errors relative to entry price for scale invariance
        q_preds = {k: float(q[k][-1]) for k, _ in QUANTILE_LEVELS}
        losses = [
            pinball_loss(y_true / entry, q_preds[k] / entry, lvl)
            for k, lvl in QUANTILE_LEVELS
        ]
        mean_pb = float(np.mean(losses))
        pinball_losses.append(mean_pb)
        # Approximate CRPS via 2x weighted pinball average across 5 quantiles
        crps_values.append(2.0 * mean_pb)

        tracker.record_outcome(y_true, q_preds["p05"], q_preds["p50"], q_preds["p95"])

        # Simple directional expectancy test net of tick slippage & spread
        conf = float(cone["confidenceScore"])
        if conf >= cfg.min_confidence:
            p50 = q_preds["p50"]
            if p50 > entry + cost_per_trade:
                trade_pnls.append((y_true - entry) - cost_per_trade)
            elif p50 < entry - cost_per_trade:
                trade_pnls.append((entry - y_true) - cost_per_trade)

    mean_pinball = float(np.mean(pinball_losses)) if pinball_losses else 1.0
    mean_crps = float(np.mean(crps_values)) if crps_values else 1.0
    net_expectancy = float(np.mean(trade_pnls)) if trade_pnls else 0.0
    emp_cov = tracker.empirical_coverage_90
    cal_err = abs(emp_cov - 0.90)

    return {
        "samples": float(len(pinball_losses)),
        "meanPinballLoss": round(mean_pinball, 8),
        "meanCrps": round(mean_crps, 8),
        "netExpectancy": round(net_expectancy, 4),
        "empiricalCoverage90": round(emp_cov, 6),
        "calibrationError": round(cal_err, 6),
    }


def run_friday_champion_challenger(
    *,
    daily_df: pd.DataFrame,
    contract: ContractSpec,
    champion: StrategyConfig,
    challenger: StrategyConfig,
    num_blocks: int = 4,
    min_score_delta: float = 0.02,
    reports_dir: Optional[Path] = None,
    as_of_utc_ms: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate challenger vs champion over M >= 4 non-overlapping blocks and apply promotion gate."""
    if num_blocks < 4:
        raise ValueError("num_blocks must be >= 4")

    changed_params = champion.diff_hyperparams(challenger)
    single_param_ok = len(changed_params) == 1

    n = len(daily_df)
    min_start = max(champion.window_len, challenger.window_len) + max(
        champion.window_len + champion.horizon_len,
        challenger.window_len + challenger.horizon_len,
    ) + 20
    max_end = n - max(champion.horizon_len, challenger.horizon_len) - 1
    usable = max(0, max_end - min_start)
    block_size = max(1, usable // num_blocks)

    block_results: List[Dict[str, object]] = []
    challenger_wins = 0
    champ_scores: List[float] = []
    chall_scores: List[float] = []
    chall_cal_errs: List[float] = []

    for b in range(num_blocks):
        b_start = min_start + b * block_size
        b_end = min(max_end, b_start + block_size)
        # Step through block at stride = horizon_len to avoid overlapping target windows
        stride = max(1, champion.horizon_len)
        eval_indices = list(range(b_start, b_end, stride))

        champ_m = evaluate_config_on_block(daily_df, contract, champion, eval_indices)
        chall_m = evaluate_config_on_block(daily_df, contract, challenger, eval_indices)

        champ_scores.append(champ_m["meanPinballLoss"])
        chall_scores.append(chall_m["meanPinballLoss"])
        chall_cal_errs.append(chall_m["calibrationError"])

        beat_block = chall_m["meanPinballLoss"] < champ_m["meanPinballLoss"]
        if beat_block:
            challenger_wins += 1

        block_results.append(
            {
                "blockIndex": b,
                "startIdx": b_start,
                "endIdx": b_end,
                "champion": champ_m,
                "challenger": chall_m,
                "challengerWonBlock": beat_block,
            }
        )

    mean_champ = float(np.mean(champ_scores)) if champ_scores else 1.0
    mean_chall = float(np.mean(chall_scores)) if chall_scores else 1.0
    score_improvement = (mean_champ - mean_chall) / max(mean_champ, 1e-12)
    mean_cal_err = float(np.mean(chall_cal_errs)) if chall_cal_errs else 1.0
    required_wins = math.ceil(0.75 * num_blocks)

    promoted = (
        single_param_ok
        and challenger_wins >= required_wins
        and score_improvement >= min_score_delta
        and mean_cal_err <= 0.05
    )

    ts_ms = as_of_utc_ms if as_of_utc_ms is not None else int(datetime.now(timezone.utc).timestamp() * 1000)
    date_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")

    report: Dict[str, object] = {
        "reportDate": date_str,
        "generatedUtcTsMs": ts_ms,
        "symbol": contract.symbol,
        "numBlocks": num_blocks,
        "requiredBlockWins": required_wins,
        "challengerBlockWins": challenger_wins,
        "changedHyperparameters": changed_params,
        "singleHyperparameterConstraintMet": single_param_ok,
        "champion": asdict(champion),
        "challenger": asdict(challenger),
        "meanChampionPinballLoss": round(mean_champ, 8),
        "meanChallengerPinballLoss": round(mean_chall, 8),
        "meanScoreImprovementPct": round(score_improvement * 100.0, 4),
        "challengerMeanCalibrationError": round(mean_cal_err, 6),
        "promoted": promoted,
        "blocks": block_results,
    }

    if reports_dir is not None:
        reports_dir = Path(reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        out_path = reports_dir / f"champion_challenger_{date_str}.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["reportPath"] = str(out_path)

    return report
