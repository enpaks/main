"""Optional MetaTrader 5 adapter interface (disabled by default in cloud containers)."""

from __future__ import annotations

from typing import AsyncIterator, Dict, List, Tuple

from backend.config import ContractSpec, DataSource, VenueType
from backend.ingestion.adapters.base import FeedAdapter


class Mt5Adapter(FeedAdapter):
    """Modular MT5 bridge disabled in cloud mode because desktop terminals require GUI display."""

    source_tag: DataSource = "mt5"
    supported_venue_types: Tuple[VenueType, ...] = ("cfd", "spot_fx")
    cloud_enabled: bool = False

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    def _guard(self) -> None:
        if not self.enabled:
            raise RuntimeError(
                "Mt5Adapter is disabled in cloud containers. Use SIMULATED, REPLAY, or OandaAdapter."
            )

    async def fetch_bars(
        self,
        contract: ContractSpec,
        timeframe: str,
        start_utc_ms: int,
        end_utc_ms: int,
    ) -> List[Dict]:
        self.assert_compatible(contract)
        self._guard()
        return []

    async def stream_ticks(self, contracts: List[ContractSpec]) -> AsyncIterator[Dict]:
        self._guard()
        if False:
            yield {}
