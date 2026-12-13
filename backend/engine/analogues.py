"""Purged ~200 historical daily analogue matcher and per-bar online Bayesian-like weight updater."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from backend.engine.indicators import compute_daily_scale_invariant_features, linear_regression_slope

DistanceMetric = Literal["euclidean", "cosine"]


def _window_feature_vector(
    r_norm: np.ndarray,
    range_pos: np.ndarray,
    rel_vol: np.ndarray,
    end_idx: int,
    window_len: int,
) -> np.ndarray:
    """Build flattened scale-invariant feature vector for [end_idx - window_len + 1 .. end_idx]."""
    start_idx = end_idx - window_len + 1
    rn = r_norm[start_idx : end_idx + 1]
    rp = range_pos[start_idx : end_idx + 1]
    rv = np.clip(rel_vol[start_idx : end_idx + 1], 0.0, 5.0) / 5.0
    slope = linear_regression_slope(rn)
    return np.concatenate([rn, rp, rv, np.array([slope], dtype=np.float64)])


def _compute_distance(a: np.ndarray, b: np.ndarray, metric: DistanceMetric = "euclidean") -> float:
    if metric == "cosine":
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return 1.0
        cos_sim = float(np.dot(a, b) / (na * nb))
        return max(0.0, 1.0 - max(-1.0, min(1.0, cos_sim)))
    # Standardized Euclidean distance (RMS per dimension so temperature stays scale-stable)
    diff = a - b
    return float(math.sqrt(float(np.mean(diff * diff))))


def _date_id(symbol: str, utc_ts_ms: int) -> str:
    dt = datetime.fromtimestamp(utc_ts_ms / 1000.0, tz=timezone.utc)
    return f"{symbol}-{dt.strftime('%Y-%m-%d')}"


@dataclass
class AnalogueMatchState:
    """Holds active top-K purged analogues plus ranked reserve candidates for eviction replacement."""

    symbol: str
    as_of_idx: int
    as_of_utc_ts_ms: int
    window_len: int
    horizon_len: int
    sigma_trailing: float
    anchor_close: float
    active: List[Dict]
    reserve: List[Dict] = field(default_factory=list)
    step_index: int = 0


class AnalogueMatcher:
    """Retrieves top-K (~200) purged non-overlapping historical daily episodes & updates weights online."""

    def __init__(
        self,
        window_len: int = 20,
        horizon_len: int = 5,
        top_k: int = 200,
        temperature: float = 0.75,
        metric: DistanceMetric = "euclidean",
        alpha_confirm: float = 0.08,
        alpha_reject: float = 0.12,
        noise_band_sigma: float = 0.15,
        eviction_floor_ratio: float = 0.15,
    ) -> None:
        self.window_len = int(window_len)
        self.horizon_len = int(horizon_len)
        self.top_k = int(top_k)
        self.temperature = max(1e-4, float(temperature))
        self.metric = metric
        self.alpha_confirm = float(alpha_confirm)
        self.alpha_reject = float(alpha_reject)
        self.noise_band_sigma = float(noise_band_sigma)
        self.eviction_floor_ratio = float(eviction_floor_ratio)

    @property
    def min_spacing_bars(self) -> int:
        return max(5, self.window_len // 4)

    @property
    def embargo_bars(self) -> int:
        return self.window_len + self.horizon_len

    def match(
        self,
        daily_df: pd.DataFrame,
        symbol: str,
        *,
        as_of_idx: Optional[int] = None,
        tick_size: float = 0.01,
        regime_tag_by_idx: Optional[Dict[int, str]] = None,
        default_regime_tag: str = "RANGE|NORMAL_VOL",
    ) -> AnalogueMatchState:
        """Find top-K purged non-overlapping historical daily episodes relative to anchor as_of_idx."""
        if daily_df.empty:
            raise ValueError("daily_df cannot be empty")

        feat_df = compute_daily_scale_invariant_features(
            daily_df.reset_index(drop=True),
            tick_size=tick_size,
            window_len=self.window_len,
        )
        n = len(feat_df)
        t_now = (n - 1) if as_of_idx is None else int(as_of_idx)
        if t_now < self.window_len - 1 or t_now >= n:
            raise ValueError(f"as_of_idx={t_now} out of range for window_len={self.window_len}, n={n}")

        r_norm = feat_df["r_norm"].to_numpy(dtype=np.float64)
        range_pos = feat_df["range_pos"].to_numpy(dtype=np.float64)
        rel_vol = feat_df["rel_vol"].to_numpy(dtype=np.float64)
        closes = feat_df["close"].to_numpy(dtype=np.float64)
        sigmas = feat_df["sigma_trailing"].to_numpy(dtype=np.float64)
        ts_arr = feat_df["utcTsMs"].to_numpy(dtype=np.int64)

        query_vec = _window_feature_vector(r_norm, range_pos, rel_vol, t_now, self.window_len)

        # Candidate eligibility:
        # 1) Has full lookback window: t_cand >= window_len - 1
        # 2) Has full realized forward horizon strictly before t_now: t_cand + horizon_len <= t_now
        # 3) Embargo purge rule: abs(t_cand - t_now) >= window_len + horizon_len
        max_eligible_idx = t_now - self.embargo_bars
        candidates: List[Tuple[float, int]] = []
        for t_cand in range(self.window_len - 1, max_eligible_idx + 1):
            if t_cand + self.horizon_len >= n:
                continue
            # Strictly enforce embargo
            if abs(t_cand - t_now) < self.embargo_bars:
                continue
            cand_vec = _window_feature_vector(r_norm, range_pos, rel_vol, t_cand, self.window_len)
            dist = _compute_distance(query_vec, cand_vec, self.metric)
            candidates.append((dist, t_cand))

        # Sort ascending by distance (tie-break deterministically by anchor index)
        candidates.sort(key=lambda item: (item[0], item[1]))

        # Non-overlapping spacing selection: at least max(5, floor(window_len / 4)) bars apart
        min_gap = self.min_spacing_bars
        selected_indices: List[int] = []
        selected_pairs: List[Tuple[float, int]] = []
        reserve_pairs: List[Tuple[float, int]] = []

        for dist, t_cand in candidates:
            if any(abs(t_cand - prev_idx) < min_gap for prev_idx in selected_indices):
                continue
            selected_indices.append(t_cand)
            if len(selected_pairs) < self.top_k:
                selected_pairs.append((dist, t_cand))
            else:
                reserve_pairs.append((dist, t_cand))

        def _build_item(dist: float, t_cand: int, weight: float) -> Dict:
            anchor_close = max(float(closes[t_cand]), 1e-12)
            anchor_sigma = max(float(sigmas[t_cand]), 1e-6)
            # Volatility-normalized cumulative forward log-return path relative to anchor close
            forward_closes = closes[t_cand + 1 : t_cand + 1 + self.horizon_len]
            proj_path = [
                float(math.log(max(float(fc), 1e-12) / anchor_close) / anchor_sigma)
                for fc in forward_closes
            ]
            sim_score = float(1.0 / (1.0 + dist))
            rtag = (
                regime_tag_by_idx.get(t_cand, default_regime_tag)
                if regime_tag_by_idx is not None
                else default_regime_tag
            )
            return {
                "analogueId": _date_id(symbol, int(ts_arr[t_cand])),
                "symbol": symbol,
                "anchorUtcTsMs": int(ts_arr[t_cand]),
                "anchorIdx": int(t_cand),
                "regimeTag": rtag,
                "similarityScore": round(sim_score, 8),
                "distance": round(float(dist), 8),
                "weight": float(weight),
                "status": "neutral",
                "projectedHorizonBars": self.horizon_len,
                "projectedPath": proj_path,
            }

        raw_weights = np.array(
            [math.exp(-dist / self.temperature) for dist, _ in selected_pairs],
            dtype=np.float64,
        )
        weight_sum = float(np.sum(raw_weights))
        if weight_sum > 0.0:
            norm_weights = raw_weights / weight_sum
        else:
            norm_weights = np.zeros_like(raw_weights)

        active_items = [
            _build_item(dist, t_cand, float(w))
            for (dist, t_cand), w in zip(selected_pairs, norm_weights)
        ]
        reserve_items = [
            _build_item(dist, t_cand, float(math.exp(-dist / self.temperature)))
            for dist, t_cand in reserve_pairs
        ]

        return AnalogueMatchState(
            symbol=symbol,
            as_of_idx=t_now,
            as_of_utc_ts_ms=int(ts_arr[t_now]),
            window_len=self.window_len,
            horizon_len=self.horizon_len,
            sigma_trailing=float(sigmas[t_now]),
            anchor_close=float(closes[t_now]),
            active=active_items,
            reserve=reserve_items,
            step_index=0,
        )

    def update_on_closed_bar(
        self,
        state: AnalogueMatchState,
        delta_r_norm: float,
        sigma_bar: float = 1.0,
    ) -> AnalogueMatchState:
        """Update analogue confirmation/rejection weights against newly closed bar return.

        Evicts analogues whose weight falls below eviction_floor_ratio * mean_weight and replaces
        them with the next-best purged candidate from the reserve pool, then renormalizes weights.
        """
        if not state.active:
            return state

        noise_band = self.noise_band_sigma * max(abs(sigma_bar), 1e-6)
        step = min(state.step_index, state.horizon_len - 1)
        mean_weight = 1.0 / len(state.active)
        eviction_floor = self.eviction_floor_ratio * mean_weight

        updated_active: List[Dict] = []
        for item in state.active:
            path = item["projectedPath"]
            prev_val = path[step - 1] if step > 0 else 0.0
            expected_inc = float(path[step] - prev_val)

            new_item = dict(item)
            if abs(delta_r_norm) > noise_band and abs(expected_inc) > 1e-12:
                if (delta_r_norm > 0 and expected_inc > 0) or (delta_r_norm < 0 and expected_inc < 0):
                    new_item["status"] = "confirmed"
                    new_item["weight"] = float(new_item["weight"]) * (1.0 + self.alpha_confirm)
                else:
                    new_item["status"] = "rejected"
                    new_item["weight"] = float(new_item["weight"]) * max(0.0, 1.0 - self.alpha_reject)
            else:
                new_item["status"] = "neutral"

            if new_item["weight"] < eviction_floor and state.reserve:
                replacement = dict(state.reserve.pop(0))
                replacement["status"] = "neutral"
                replacement["weight"] = mean_weight
                updated_active.append(replacement)
            else:
                updated_active.append(new_item)

        total_w = sum(max(0.0, float(x["weight"])) for x in updated_active)
        if total_w > 0.0:
            for x in updated_active:
                x["weight"] = float(x["weight"]) / total_w
        else:
            eq_w = 1.0 / len(updated_active)
            for x in updated_active:
                x["weight"] = eq_w

        state.active = updated_active
        state.step_index = min(state.step_index + 1, state.horizon_len - 1)
        return state
