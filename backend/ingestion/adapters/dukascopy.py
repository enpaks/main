"""Dukascopy historical archive loader (CSV / exported bar archives)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional

from backend.config import ContractSpec, DataSource, VenueType
from backend.ingestion.adapters.base import FeedAdapter


class DukascopyAdapter(FeedAdapter):
    """Loads Dukascopy historical FX/CFD/commodity archive files into UTC OhlcvBarRecords."""

    source_tag: DataSource = "dukascopy"
    supported_venue_types: tuple[VenueType, ...] = ("spot_fx", "cfd", "commodity", "simulated")  # type: ignore[assignment]
    cloud_enabled: bool = True

    def __init__(self, archive_dir: Optional[Path] = None) -> None:
        self.archive_dir = Path(archive_dir) if archive_dir else None

    def load_csv(self, csv_path: Path, contract: ContractSpec, timeframe: str) -> List[Dict]:
        """Parse a Dukascopy UTC CSV export (timestamp,open,high,low,close,volume)."""
        records: List[Dict] = []
        with Path(csv_path).open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ts_raw = row.get("utcTsMs") or row.get("timestamp") or row.get("Gmt time") or ""
                if ts_raw.isdigit():
                    ts_ms = int(ts_raw)
                else:
                    dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    ts_ms = int(dt.astimezone(timezone.utc).timestamp() * 1000)
                records.append(
                    {
                        "symbol": contract.symbol,
                        "timeframe": timeframe,
                        "utcTsMs": ts_ms,
                        "open": float(row.get("open") or row.get("Open") or 0.0),
                        "high": float(row.get("high") or row.get("High") or 0.0),
                        "low": float(row.get("low") or row.get("Low") or 0.0),
                        "close": float(row.get("close") or row.get("Close") or 0.0),
                        "volume": max(0.0, float(row.get("volume") or row.get("Volume") or 0.0)),
                        "source": self.source_tag,
                    }
                )
        return records

    async def fetch_bars(
        self,
        contract: ContractSpec,
        timeframe: str,
        start_utc_ms: int,
        end_utc_ms: int,
    ) -> List[Dict]:
        if self.archive_dir is None:
            return []
        candidate = self.archive_dir / f"{contract.symbol}_{timeframe}.csv"
        if not candidate.exists():
            return []
        rows = self.load_csv(candidate, contract, timeframe)
        return [r for r in rows if start_utc_ms <= r["utcTsMs"] <= end_utc_ms]

    async def stream_ticks(self, contracts: List[ContractSpec]) -> AsyncIterator[Dict]:
        if False:
            yield {}
