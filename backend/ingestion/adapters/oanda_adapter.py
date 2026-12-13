"""OANDA v20 cloud REST & streaming adapter with HTTP 429 Retry-After handling."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import AsyncIterator, Dict, List, Optional, Tuple

import httpx

from backend.config import ContractSpec, DataSource, VenueType
from backend.ingestion.adapters.base import FeedAdapter

OANDA_INSTRUMENT_MAP: Dict[str, str] = {
    "BTCUSD": "BTC_USD",
}

OANDA_GRANULARITY_MAP: Dict[str, str] = {
    "15m": "M15",
    "1h": "H1",
    "4h": "H4",
    "1d": "D",
    "1w": "W",
}


class OandaAdapter(FeedAdapter):
    """Cloud-friendly OANDA v20 REST/stream adapter restricted to spot_fx and cfd instruments."""

    source_tag: DataSource = "oanda"
    supported_venue_types: Tuple[VenueType, ...] = ("spot_fx", "cfd")
    cloud_enabled: bool = True

    def __init__(
        self,
        api_key: str,
        account_id: str,
        env: str = "practice",
        timeout_sec: float = 15.0,
    ) -> None:
        self.api_key = api_key
        self.account_id = account_id
        self.env = env
        self.timeout_sec = timeout_sec
        self.rest_base = (
            "https://api-fxtrade.oanda.com"
            if env == "live"
            else "https://api-fxpractice.oanda.com"
        )
        self.stream_base = (
            "https://stream-fxtrade.oanda.com"
            if env == "live"
            else "https://stream-fxpractice.oanda.com"
        )
        self.rate_limited_until_ms: int = 0

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.account_id)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept-Datetime-Format": "UNIX",
        }

    async def fetch_bars(
        self,
        contract: ContractSpec,
        timeframe: str,
        start_utc_ms: int,
        end_utc_ms: int,
    ) -> List[Dict]:
        self.assert_compatible(contract)
        if not self.is_configured:
            return []
        instrument = OANDA_INSTRUMENT_MAP.get(contract.symbol)
        granularity = OANDA_GRANULARITY_MAP.get(timeframe)
        if not instrument or not granularity:
            return []

        url = f"{self.rest_base}/v3/instruments/{instrument}/candles"
        params = {
            "granularity": granularity,
            "price": "M",
            "from": str(start_utc_ms / 1000.0),
            "to": str(end_utc_ms / 1000.0),
        }
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.get(url, headers=self._headers(), params=params)
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", "5"))
                now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
                self.rate_limited_until_ms = now_ms + int(retry_after * 1000)
                await asyncio.sleep(min(retry_after, 30.0))
                return []
            resp.raise_for_status()
            data = resp.json()

        bars: List[Dict] = []
        for candle in data.get("candles", []):
            if not candle.get("complete", False):
                continue
            mid = candle.get("mid", {})
            ts_ms = int(float(candle["time"]) * 1000)
            bars.append(
                {
                    "symbol": contract.symbol,
                    "timeframe": timeframe,
                    "utcTsMs": ts_ms,
                    "open": float(mid["o"]),
                    "high": float(mid["h"]),
                    "low": float(mid["l"]),
                    "close": float(mid["c"]),
                    "volume": max(0.0, float(candle.get("volume", 0.0))),
                    "source": self.source_tag,
                }
            )
        return bars

    async def stream_ticks(self, contracts: List[ContractSpec]) -> AsyncIterator[Dict]:
        if not self.is_configured:
            return
        instruments = []
        rev_map: Dict[str, str] = {}
        for c in contracts:
            if c.venueType in self.supported_venue_types and c.symbol in OANDA_INSTRUMENT_MAP:
                inst = OANDA_INSTRUMENT_MAP[c.symbol]
                instruments.append(inst)
                rev_map[inst] = c.symbol
        if not instruments:
            return

        url = f"{self.stream_base}/v3/accounts/{self.account_id}/pricing/stream"
        params = {"instruments": ",".join(instruments)}
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("GET", url, headers=self._headers(), params=params) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    import json

                    msg = json.loads(line)
                    if msg.get("type") != "PRICE":
                        continue
                    sym = rev_map.get(msg.get("instrument", ""))
                    if not sym:
                        continue
                    bids = msg.get("bids") or []
                    asks = msg.get("asks") or []
                    if not bids or not asks:
                        continue
                    bid = float(bids[0]["price"])
                    ask = float(asks[0]["price"])
                    yield {
                        "symbol": sym,
                        "bid": bid,
                        "ask": ask,
                        "mid": (bid + ask) / 2.0,
                        "utcTsMs": int(float(msg["time"]) * 1000),
                        "source": self.source_tag,
                    }
