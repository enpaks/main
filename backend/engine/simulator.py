"""Deterministic seeded PRNG (mulberry32 / sfc32), synthetic Bitcoin generator, and sub-step [subLow, subHigh] fill engine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import pandas as pd

from backend.config import AUG_2026_UTC_MS, TIMEFRAME_MS, ContractSpec

PrngAlgorithm = Literal["mulberry32", "sfc32"]


class Mulberry32:
    """Bit-exact 32-bit mulberry32 PRNG matching JavaScript Math.imul semantics."""

    def __init__(self, seed: int) -> None:
        self.initial_seed = int(seed) & 0xFFFFFFFF
        self._state = self.initial_seed
        self.step_count = 0

    @staticmethod
    def _imul(a: int, b: int) -> int:
        return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF

    def next_float(self) -> float:
        self._state = (self._state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self._state
        t = self._imul(t ^ (t >> 15), t | 1)
        t = (t ^ ((t + self._imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        out = ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
        self.step_count += 1
        return out

    def next_normal(self) -> float:
        u1 = max(self.next_float(), 1e-12)
        u2 = self.next_float()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


class Sfc32:
    """Bit-exact 32-bit sfc32 PRNG matching JavaScript unsigned 32-bit shifts."""

    def __init__(self, seed: int) -> None:
        s = int(seed) & 0xFFFFFFFF
        self.initial_seed = s
        self.a = s
        self.b = (s ^ 0x9E3779B9) & 0xFFFFFFFF
        self.c = (s ^ 0x85EBCA6B) & 0xFFFFFFFF
        self.d = 1
        self.step_count = 0

    def next_float(self) -> float:
        t = (self.a + self.b + self.d) & 0xFFFFFFFF
        self.d = (self.d + 1) & 0xFFFFFFFF
        self.a = (self.b ^ (self.b >> 9)) & 0xFFFFFFFF
        self.b = (self.c + ((self.c << 3) & 0xFFFFFFFF)) & 0xFFFFFFFF
        self.c = (((self.c << 21) & 0xFFFFFFFF) | (self.c >> 11)) & 0xFFFFFFFF
        self.c = (self.c + t) & 0xFFFFFFFF
        self.step_count += 1
        return t / 4294967296.0

    def next_normal(self) -> float:
        u1 = max(self.next_float(), 1e-12)
        u2 = self.next_float()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def make_prng(algorithm: PrngAlgorithm, seed: int) -> Mulberry32 | Sfc32:
    if algorithm == "sfc32":
        return Sfc32(seed)
    return Mulberry32(seed)


def generate_synthetic_history(
    contract: ContractSpec,
    *,
    seed: int = 20260801,
    algorithm: PrngAlgorithm = "mulberry32",
    daily_bars: int = 1200,
    intraday_15m_bars: int = 240,
    end_utc_ms: int = AUG_2026_UTC_MS,
    volatility_scale: float = 1.0,
) -> Dict[str, pd.DataFrame]:
    """Generate deterministic multi-timeframe Bitcoin OHLCV history ending at end_utc_ms.

    Produces enough daily bars (~1200) and weekly bars (~170) for 200 purged non-overlapping
    daily analogues and 52-week regime classification immediately on startup.
    """
    symbol_salt = sum((idx + 1) * ord(ch) for idx, ch in enumerate(contract.symbol))
    prng = make_prng(algorithm, seed ^ (symbol_salt * 2654435761))

    daily_step_ms = TIMEFRAME_MS["1d"]
    start_daily_ms = end_utc_ms - (daily_bars - 1) * daily_step_ms
    sigma_daily = (contract.annualizedVol / math.sqrt(365.0)) * max(0.1, volatility_scale)

    # Start earlier price and evolve with cyclical macro regimes + stochastic shocks
    price = contract.initialPrice * 0.45
    daily_rows: List[Dict] = []

    for i in range(daily_bars):
        ts_ms = start_daily_ms + i * daily_step_ms
        # Smooth macro cycle drift so distinct bull/bear/range regimes emerge cleanly
        regime_drift = 0.0005 + 0.0014 * math.sin(2.0 * math.pi * i / 210.0)
        vol_mult = 0.75 + 0.55 * abs(math.sin(2.0 * math.pi * i / 95.0))
        z = prng.next_normal()
        shock = 0.0
        if prng.next_float() < 0.015:
            shock = prng.next_normal() * sigma_daily * 2.4

        log_ret = regime_drift + sigma_daily * vol_mult * z + shock
        open_px = contract.snap_price(price)
        close_px = contract.snap_price(max(contract.tickSize * 10, open_px * math.exp(log_ret)))
        wick_up = abs(prng.next_normal()) * sigma_daily * vol_mult * 0.45
        wick_dn = abs(prng.next_normal()) * sigma_daily * vol_mult * 0.45
        high_px = contract.snap_price(max(open_px, close_px) * (1.0 + wick_up))
        low_px = contract.snap_price(max(contract.tickSize, min(open_px, close_px) * (1.0 - wick_dn)))
        low_px = min(low_px, open_px, close_px)
        high_px = max(high_px, open_px, close_px)
        vol = round(max(10.0, 12000.0 * (0.6 + 0.8 * abs(z) + 0.4 * vol_mult)), 4)

        daily_rows.append(
            {
                "symbol": contract.symbol,
                "timeframe": "1d",
                "utcTsMs": ts_ms,
                "open": open_px,
                "high": high_px,
                "low": low_px,
                "close": close_px,
                "volume": vol,
                "source": "sim_prng",
            }
        )
        price = close_px

    # Rescale smoothly so final daily close matches contract.initialPrice while preserving log-returns
    scale_factor = contract.initialPrice / max(daily_rows[-1]["close"], 1e-6)
    for r in daily_rows:
        r["open"] = contract.snap_price(r["open"] * scale_factor)
        r["high"] = contract.snap_price(r["high"] * scale_factor)
        r["low"] = contract.snap_price(r["low"] * scale_factor)
        r["close"] = contract.snap_price(r["close"] * scale_factor)
        r["low"] = min(r["low"], r["open"], r["close"])
        r["high"] = max(r["high"], r["open"], r["close"])

    daily_df = pd.DataFrame(daily_rows)

    # Aggregate 1w deterministically from daily bars
    from backend.ingestion.scheduler import aggregate_bars

    weekly_rows = aggregate_bars(daily_rows, "1w")
    weekly_df = pd.DataFrame(weekly_rows)

    # Generate 15m intraday bars ending at end_utc_ms anchored to final daily close
    m15_step = TIMEFRAME_MS["15m"]
    sigma_15m = sigma_daily / math.sqrt(96.0)
    start_15m = end_utc_ms - (intraday_15m_bars - 1) * m15_step
    px = daily_rows[-1]["close"] * 0.992
    m15_rows: List[Dict] = []

    for i in range(intraday_15m_bars):
        ts_ms = start_15m + i * m15_step
        z = prng.next_normal()
        open_px = contract.snap_price(px)
        close_px = contract.snap_price(max(contract.tickSize * 10, open_px * math.exp(sigma_15m * z)))
        wick_u = abs(prng.next_normal()) * sigma_15m * 0.5
        wick_d = abs(prng.next_normal()) * sigma_15m * 0.5
        high_px = contract.snap_price(max(open_px, close_px) * (1.0 + wick_u))
        low_px = contract.snap_price(max(contract.tickSize, min(open_px, close_px) * (1.0 - wick_d)))
        low_px = min(low_px, open_px, close_px)
        high_px = max(high_px, open_px, close_px)
        vol = round(max(1.0, 140.0 * (0.5 + abs(z))), 4)
        m15_rows.append(
            {
                "symbol": contract.symbol,
                "timeframe": "15m",
                "utcTsMs": ts_ms,
                "open": open_px,
                "high": high_px,
                "low": low_px,
                "close": close_px,
                "volume": vol,
                "source": "sim_prng",
            }
        )
        px = close_px

    m15_df = pd.DataFrame(m15_rows)
    return {"1d": daily_df, "1w": weekly_df, "15m": m15_df}


@dataclass
class SimPosition:
    positionId: str
    symbol: str
    side: Literal["LONG", "SHORT"]
    qty: float
    entryPrice: float
    markPrice: float
    openedUtcTsMs: int
    stopLoss: Optional[float] = None
    takeProfit: Optional[float] = None
    realizedPnl: float = 0.0
    unrealizedPnl: float = 0.0


def evaluate_substep_fills(
    positions: List[SimPosition],
    *,
    contract: ContractSpec,
    sub_low: float,
    sub_high: float,
    sub_close: float,
    sub_utc_ts_ms: int,
) -> Tuple[List[SimPosition], List[Dict]]:
    """Test resting SL/TP against every sub-step [subLow, subHigh] interval (x1..x100 parity)."""
    remaining: List[SimPosition] = []
    closed_events: List[Dict] = []

    for pos in positions:
        if pos.symbol != contract.symbol:
            remaining.append(pos)
            continue

        fill_price: Optional[float] = None
        exit_reason: Optional[str] = None

        if pos.side == "LONG":
            # Conservative ordering when both touched in same sub-step: SL checked first
            if pos.stopLoss is not None and sub_low <= pos.stopLoss:
                fill_price = contract.snap_price(pos.stopLoss)
                exit_reason = "SL"
            elif pos.takeProfit is not None and sub_high >= pos.takeProfit:
                fill_price = contract.snap_price(pos.takeProfit)
                exit_reason = "TP"
        else:
            if pos.stopLoss is not None and sub_high >= pos.stopLoss:
                fill_price = contract.snap_price(pos.stopLoss)
                exit_reason = "SL"
            elif pos.takeProfit is not None and sub_low <= pos.takeProfit:
                fill_price = contract.snap_price(pos.takeProfit)
                exit_reason = "TP"

        if fill_price is not None and exit_reason is not None:
            direction = 1.0 if pos.side == "LONG" else -1.0
            pnl = (fill_price - pos.entryPrice) * direction * pos.qty * contract.pointValue
            closed_events.append(
                {
                    "positionId": pos.positionId,
                    "symbol": pos.symbol,
                    "side": pos.side,
                    "qty": pos.qty,
                    "entryPrice": pos.entryPrice,
                    "exitPrice": fill_price,
                    "exitReason": exit_reason,
                    "realizedPnl": round(pnl, 4),
                    "closedUtcTsMs": int(sub_utc_ts_ms),
                }
            )
        else:
            direction = 1.0 if pos.side == "LONG" else -1.0
            pos.markPrice = sub_close
            pos.unrealizedPnl = round((sub_close - pos.entryPrice) * direction * pos.qty * contract.pointValue, 4)
            remaining.append(pos)

    return remaining, closed_events
