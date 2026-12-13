"""Pure vectorized indicators, scale-invariant daily features, weekly regime, and 15m SMC structure."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20) -> np.ndarray:
    """Trailing simple/Wilder ATR with zero lookahead."""
    n = len(close)
    if n == 0:
        return np.array([], dtype=np.float64)
    prev_close = np.empty(n, dtype=np.float64)
    prev_close[0] = close[0]
    prev_close[1:] = close[:-1]
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
    )
    atr = pd.Series(tr).rolling(window=period, min_periods=1).mean().to_numpy(dtype=np.float64)
    return atr


def compute_realized_vol(close: np.ndarray, period: int = 20) -> np.ndarray:
    """Trailing realized log-return standard deviation (floored at 1e-6)."""
    n = len(close)
    if n == 0:
        return np.array([], dtype=np.float64)
    safe_close = np.maximum(close, 1e-12)
    log_ret = np.zeros(n, dtype=np.float64)
    if n > 1:
        log_ret[1:] = np.log(safe_close[1:] / safe_close[:-1])
    vol = pd.Series(log_ret).rolling(window=period, min_periods=2).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
    return np.maximum(vol, 1e-6)


def compute_daily_scale_invariant_features(
    df: pd.DataFrame,
    tick_size: float = 0.01,
    window_len: int = 20,
) -> pd.DataFrame:
    """Compute strictly scale-invariant per-bar features (r_norm, range_pos, rel_vol, sigma_trailing).

    Prohibits raw price differences so regimes at different price levels compare shape and energy only.
    """
    out = df.copy()
    close = out["close"].to_numpy(dtype=np.float64)
    high = out["high"].to_numpy(dtype=np.float64)
    low = out["low"].to_numpy(dtype=np.float64)
    volume = np.maximum(out["volume"].to_numpy(dtype=np.float64), 0.0)

    n = len(close)
    safe_close = np.maximum(close, 1e-12)
    log_ret = np.zeros(n, dtype=np.float64)
    if n > 1:
        log_ret[1:] = np.log(safe_close[1:] / safe_close[:-1])

    atr_20 = compute_atr(high, low, close, period=window_len)
    atr_pct = atr_20 / safe_close
    realized_vol = compute_realized_vol(close, period=window_len)
    sigma_trailing = np.maximum(np.where(atr_pct > 1e-6, atr_pct, realized_vol), 1e-6)

    r_norm = log_ret / sigma_trailing

    low_20d = pd.Series(low).rolling(window=window_len, min_periods=1).min().to_numpy(dtype=np.float64)
    high_20d = pd.Series(high).rolling(window=window_len, min_periods=1).max().to_numpy(dtype=np.float64)
    denom = np.maximum(high_20d - low_20d, max(tick_size, 1e-9))
    range_pos = np.clip((close - low_20d) / denom, 0.0, 1.0)

    mean_vol_20d = np.maximum(
        pd.Series(volume).rolling(window=window_len, min_periods=1).mean().to_numpy(dtype=np.float64),
        1e-6,
    )
    rel_vol = volume / mean_vol_20d

    out["sigma_trailing"] = sigma_trailing
    out["r_norm"] = r_norm
    out["range_pos"] = range_pos
    out["rel_vol"] = rel_vol
    out["atr_20"] = atr_20
    return out


def linear_regression_slope(values: np.ndarray) -> float:
    """Closed-form OLS slope of values across 0..N-1."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_mean = (n - 1) / 2.0
    y_mean = float(np.mean(values))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum((x - x_mean) * (values - y_mean)) / denom)


def classify_weekly_regime(weekly_df: pd.DataFrame) -> Dict[str, object]:
    """Classify 1w trend (UPTREND/DOWNTREND/RANGE) and volBucket (LOW/NORMAL/HIGH_VOL).

    Uses up to 52 closed weekly bars (minimum 26 bars required before classifying).
    """
    n = len(weekly_df)
    if n < 26:
        return {
            "trend": "RANGE",
            "volBucket": "NORMAL_VOL",
            "regimeTag": "RANGE|NORMAL_VOL",
            "barsUsed": n,
            "classified": False,
        }

    tail = weekly_df.iloc[-52:]
    closes = tail["close"].to_numpy(dtype=np.float64)
    safe_closes = np.maximum(closes, 1e-12)
    log_rets = np.diff(np.log(safe_closes))

    fast_ma = float(np.mean(closes[-10:]))
    slow_ma = float(np.mean(closes[-26:]))
    slope = linear_regression_slope(np.log(safe_closes))

    if fast_ma > slow_ma * 1.01 and slope > 0.0012:
        trend = "UPTREND"
    elif fast_ma < slow_ma * 0.99 and slope < -0.0012:
        trend = "DOWNTREND"
    else:
        trend = "RANGE"

    # Rolling 8-week realized vol percentile across the 52-week lookback
    vol_series = pd.Series(log_rets).rolling(window=8, min_periods=4).std(ddof=0).dropna()
    if len(vol_series) >= 4:
        curr_vol = float(vol_series.iloc[-1])
        pct = float((vol_series <= curr_vol).mean())
        if pct < 0.30:
            vol_bucket = "LOW_VOL"
        elif pct > 0.70:
            vol_bucket = "HIGH_VOL"
        else:
            vol_bucket = "NORMAL_VOL"
    else:
        vol_bucket = "NORMAL_VOL"

    return {
        "trend": trend,
        "volBucket": vol_bucket,
        "regimeTag": f"{trend}|{vol_bucket}",
        "barsUsed": len(tail),
        "classified": True,
    }


def compute_vwap(df: pd.DataFrame) -> np.ndarray:
    """Cumulative session VWAP over the provided slice."""
    typical = (
        df["high"].to_numpy(dtype=np.float64)
        + df["low"].to_numpy(dtype=np.float64)
        + df["close"].to_numpy(dtype=np.float64)
    ) / 3.0
    vol = np.maximum(df["volume"].to_numpy(dtype=np.float64), 1e-6)
    cum_pv = np.cumsum(typical * vol)
    cum_v = np.cumsum(vol)
    return cum_pv / np.maximum(cum_v, 1e-6)


def compute_cvd(df: pd.DataFrame) -> np.ndarray:
    """Approximate Cumulative Volume Delta from bar close position inside [low, high]."""
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    vol = np.maximum(df["volume"].to_numpy(dtype=np.float64), 0.0)
    span = np.maximum(high - low, 1e-9)
    delta_ratio = ((close - low) - (high - close)) / span  # in [-1, 1]
    bar_delta = vol * delta_ratio
    return np.cumsum(bar_delta)


def compute_volume_profile(df: pd.DataFrame, bins: int = 24) -> List[Dict[str, float]]:
    """Compute price-bucketed volume profile nodes over the provided slice."""
    if df.empty:
        return []
    low_min = float(df["low"].min())
    high_max = float(df["high"].max())
    if high_max <= low_min:
        return [{"price": low_min, "volume": float(df["volume"].sum())}]
    edges = np.linspace(low_min, high_max, bins + 1)
    typical = ((df["high"] + df["low"] + df["close"]) / 3.0).to_numpy(dtype=np.float64)
    vols = np.maximum(df["volume"].to_numpy(dtype=np.float64), 0.0)
    hist, _ = np.histogram(typical, bins=edges, weights=vols)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return [{"price": float(c), "volume": float(v)} for c, v in zip(centers, hist)]


def detect_smc_structure(df_15m: pd.DataFrame, tick_size: float = 0.01) -> Dict[str, object]:
    """Detect Order Blocks, BOS/CHoCH structural breaks, and nearest resting liquidity levels."""
    if len(df_15m) < 10:
        last_close = float(df_15m["close"].iloc[-1]) if not df_15m.empty else 0.0
        return {
            "structureEvent": "NONE",
            "orderBlocks": [],
            "liquiditySweeps": [],
            "nearestLiquidityAbove": last_close + tick_size * 10,
            "nearestLiquidityBelow": max(tick_size, last_close - tick_size * 10),
        }

    tail = df_15m.iloc[-192:].reset_index(drop=True)
    highs = tail["high"].to_numpy(dtype=np.float64)
    lows = tail["low"].to_numpy(dtype=np.float64)
    opens = tail["open"].to_numpy(dtype=np.float64)
    closes = tail["close"].to_numpy(dtype=np.float64)
    ts = tail["utcTsMs"].to_numpy(dtype=np.int64)
    n = len(tail)

    swing_highs: List[Tuple[int, float]] = []
    swing_lows: List[Tuple[int, float]] = []
    for i in range(2, n - 2):
        if highs[i] > highs[i - 1] and highs[i] > highs[i - 2] and highs[i] >= highs[i + 1] and highs[i] >= highs[i + 2]:
            swing_highs.append((i, float(highs[i])))
        if lows[i] < lows[i - 1] and lows[i] < lows[i - 2] and lows[i] <= lows[i + 1] and lows[i] <= lows[i + 2]:
            swing_lows.append((i, float(lows[i])))

    last_close = float(closes[-1])
    last_high = float(highs[-1])
    last_low = float(lows[-1])

    structure_event = "NONE"
    prev_swing_high = swing_highs[-1][1] if swing_highs else float(np.max(highs[:-1]))
    prev_swing_low = swing_lows[-1][1] if swing_lows else float(np.min(lows[:-1]))

    prior_trend_up = len(swing_highs) >= 2 and swing_highs[-1][1] > swing_highs[-2][1]
    if last_close > prev_swing_high:
        structure_event = "BOS_BULL" if prior_trend_up else "CHOCH_BULL"
    elif last_close < prev_swing_low:
        structure_event = "CHOCH_BEAR" if prior_trend_up else "BOS_BEAR"

    # Order Blocks: last opposing candle prior to impulsive move
    order_blocks: List[Dict[str, object]] = []
    for i in range(max(1, n - 40), n - 1):
        body_next = abs(closes[i + 1] - opens[i + 1])
        body_curr = max(abs(closes[i] - opens[i]), tick_size)
        if closes[i] < opens[i] and closes[i + 1] > opens[i + 1] and body_next > 1.8 * body_curr:
            order_blocks.append(
                {
                    "type": "BULL_OB",
                    "utcTsMs": int(ts[i]),
                    "low": float(lows[i]),
                    "high": float(highs[i]),
                }
            )
        elif closes[i] > opens[i] and closes[i + 1] < opens[i + 1] and body_next > 1.8 * body_curr:
            order_blocks.append(
                {
                    "type": "BEAR_OB",
                    "utcTsMs": int(ts[i]),
                    "low": float(lows[i]),
                    "high": float(highs[i]),
                }
            )

    # Liquidity sweeps: wick past swing level followed by close back inside
    sweeps: List[Dict[str, object]] = []
    if last_high > prev_swing_high and last_close < prev_swing_high:
        sweeps.append({"side": "BUY_SIDE_SWEEP", "level": prev_swing_high, "utcTsMs": int(ts[-1])})
    if last_low < prev_swing_low and last_close > prev_swing_low:
        sweeps.append({"side": "SELL_SIDE_SWEEP", "level": prev_swing_low, "utcTsMs": int(ts[-1])})

    above_levels = [lvl for _, lvl in swing_highs if lvl > last_close]
    below_levels = [lvl for _, lvl in swing_lows if lvl < last_close]
    nearest_above = min(above_levels) if above_levels else float(np.max(highs))
    nearest_below = max(below_levels) if below_levels else float(np.min(lows))

    return {
        "structureEvent": structure_event,
        "orderBlocks": order_blocks[-6:],
        "liquiditySweeps": sweeps,
        "nearestLiquidityAbove": float(nearest_above),
        "nearestLiquidityBelow": float(nearest_below),
    }


def compute_intraday_15m_summary(
    df_15m: pd.DataFrame,
    atr_1d: float,
    tick_size: float = 0.01,
) -> Dict[str, object]:
    """Build complete intraday15mSummary over up to 192 closed 15m bars (48 hours)."""
    if df_15m.empty:
        return {
            "close": 0.0,
            "atr1d": float(atr_1d),
            "vwap": 0.0,
            "cvdDelta": 0.0,
            "structureEvent": "NONE",
            "nearestLiquidityAbove": 0.0,
            "nearestLiquidityBelow": 0.0,
            "orderBlocks": [],
            "volumeProfile": [],
        }

    tail = df_15m.iloc[-192:].reset_index(drop=True)
    vwap_arr = compute_vwap(tail)
    cvd_arr = compute_cvd(tail)
    cvd_delta = float(cvd_arr[-1] - (cvd_arr[-2] if len(cvd_arr) > 1 else 0.0))
    smc = detect_smc_structure(tail, tick_size=tick_size)
    vol_profile = compute_volume_profile(tail, bins=20)

    return {
        "close": float(tail["close"].iloc[-1]),
        "atr1d": float(atr_1d),
        "vwap": float(vwap_arr[-1]),
        "cvdDelta": round(cvd_delta, 4),
        "structureEvent": smc["structureEvent"],
        "nearestLiquidityAbove": smc["nearestLiquidityAbove"],
        "nearestLiquidityBelow": smc["nearestLiquidityBelow"],
        "orderBlocks": smc["orderBlocks"],
        "liquiditySweeps": smc["liquiditySweeps"],
        "volumeProfile": vol_profile,
    }
