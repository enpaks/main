"""Abstract feed adapter interface enforcing venue segregation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator, Dict, List, Optional, Tuple

from backend.config import ContractSpec, DataSource, VenueType


class FeedAdapter(ABC):
    """Base interface for cloud REST/stream and optional desktop bridge adapters."""

    source_tag: DataSource = "sim_prng"
    supported_venue_types: Tuple[VenueType, ...] = ("simulated",)
    cloud_enabled: bool = True

    def assert_compatible(self, contract: ContractSpec) -> None:
        """Prevent merging incompatible venues (e.g., futures NQ vs CFD US100_CFD)."""
        if contract.venueType not in self.supported_venue_types:
            raise ValueError(
                f"Adapter {self.__class__.__name__} does not support venueType={contract.venueType} "
                f"for symbol {contract.symbol}"
            )

    @abstractmethod
    async def fetch_bars(
        self,
        contract: ContractSpec,
        timeframe: str,
        start_utc_ms: int,
        end_utc_ms: int,
    ) -> List[Dict]:
        """Fetch historical OHLCV bars normalized to OhlcvBarRecord dicts."""

    @abstractmethod
    async def stream_ticks(self, contracts: List[ContractSpec]) -> AsyncIterator[Dict]:
        """Yield live tick dictionaries."""

    def health(self) -> Dict[str, object]:
        return {
            "adapter": self.__class__.__name__,
            "source": self.source_tag,
            "cloudEnabled": self.cloud_enabled,
        }
