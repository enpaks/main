"""Optional Interactive Brokers adapter interface (disabled by default in cloud containers)."""

from __future__ import annotations

from typing import AsyncIterator, Dict, List, Tuple

from backend.config import ContractSpec, DataSource, VenueType
from backend.ingestion.adapters.base import FeedAdapter


class IbkrAdapter(FeedAdapter):
    """Modular IBKR TWS/Gateway bridge disabled in cloud mode."""

    source_tag: DataSource = "ibkr"
    supported_venue_types: Tuple[VenueType, ...] = ("futures", "spot_fx")
    cloud_enabled: bool = False

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    def _guard(self) -> None:
        if not self.enabled:
            raise RuntimeError(
                "IbkrAdapter is disabled in cloud containers. Use SIMULATED, REPLAY, or OandaAdapter."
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
