"""15m UTC close scheduler (+2..+5s grace buffer) and deterministic higher-timeframe aggregation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Awaitable, Callable, Dict, Iterable, List, Optional

from backend.config import TIMEFRAME_MS


def floor_utc_bucket(utc_ts_ms: int, timeframe: str) -> int:
    """Floor UTC epoch milliseconds to canonical UTC boundary for timeframe."""
    if timeframe not in TIMEFRAME_MS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    if timeframe == "1w":
        # Align weekly bars to Monday 00:00:00 UTC
        dt = datetime.fromtimestamp(utc_ts_ms / 1000.0, tz=timezone.utc)
        monday = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        monday_ts = int(monday.timestamp() * 1000) - dt.weekday() * TIMEFRAME_MS["1d"]
        return monday_ts
    step = TIMEFRAME_MS[timeframe]
    return (int(utc_ts_ms) // step) * step


def next_15m_close_trigger_utc(now_utc_ms: int, buffer_sec: int = 3) -> int:
    """Return next UTC timestamp (ms) matching 00:00:03, 00:15:03, 00:30:03, 00:45:03 UTC."""
    clamped_buf = max(2, min(5, int(buffer_sec)))
    step = TIMEFRAME_MS["15m"]
    buf_ms = clamped_buf * 1000
    current_boundary = (int(now_utc_ms) // step) * step
    candidate = current_boundary + buf_ms
    if now_utc_ms >= candidate:
        return current_boundary + step + buf_ms
    return candidate


def aggregate_bars(
    lower_bars: Iterable[Dict],
    target_timeframe: str,
) -> List[Dict]:
    """Deterministically aggregate validated lower-timeframe bars into 1h, 4h, 1d, or 1w UTC bars."""
    if target_timeframe not in ("1h", "4h", "1d", "1w"):
        raise ValueError(f"Target timeframe must be one of 1h, 4h, 1d, 1w; got {target_timeframe}")

    sorted_bars = sorted(lower_bars, key=lambda b: (b["symbol"], int(b["utcTsMs"])))
    grouped: Dict[tuple[str, int], Dict] = {}

    for bar in sorted_bars:
        sym = str(bar["symbol"])
        bucket_ts = floor_utc_bucket(int(bar["utcTsMs"]), target_timeframe)
        key = (sym, bucket_ts)
        o = float(bar["open"])
        h = float(bar["high"])
        l = float(bar["low"])
        c = float(bar["close"])
        v = max(0.0, float(bar["volume"]))
        src = bar.get("source", "sim_prng")

        if key not in grouped:
            grouped[key] = {
                "symbol": sym,
                "timeframe": target_timeframe,
                "utcTsMs": bucket_ts,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "source": src,
            }
        else:
            agg = grouped[key]
            agg["high"] = max(agg["high"], h)
            agg["low"] = min(agg["low"], l)
            agg["close"] = c
            agg["volume"] = round(agg["volume"] + v, 6)
            agg["source"] = src

    return [grouped[k] for k in sorted(grouped.keys())]


class BarCloseScheduler:
    """Async scheduler firing +buffer_sec (default 3s) after each 15m UTC boundary."""

    def __init__(
        self,
        callback: Callable[[int], Awaitable[None]],
        buffer_sec: int = 3,
    ) -> None:
        self.callback = callback
        self.buffer_sec = max(2, min(5, int(buffer_sec)))
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            trigger_ms = next_15m_close_trigger_utc(now_ms, self.buffer_sec)
            wait_sec = max(0.05, (trigger_ms - now_ms) / 1000.0)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=wait_sec)
                break
            except asyncio.TimeoutError:
                bar_close_ms = trigger_ms - self.buffer_sec * 1000
                await self.callback(bar_close_ms)
