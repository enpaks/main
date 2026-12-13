"""Append-only daily raw wire capture logger (data/raw/YYYY-MM-DD.ndjson)."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


class RawWireLogger:
    """Appends raw inbound feed payloads verbatim as NDJSON prior to parsing or DB writes."""

    def __init__(self, raw_dir: Path) -> None:
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._dirty_files: set[Path] = set()

    def _date_str(self, utc_ts_ms: Optional[int] = None) -> str:
        if utc_ts_ms is None:
            dt = datetime.now(timezone.utc)
        else:
            dt = datetime.fromtimestamp(utc_ts_ms / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d")

    def path_for_day(self, date_str: str) -> Path:
        return self.raw_dir / f"{date_str}.ndjson"

    def append(
        self,
        payload: Dict[str, Any],
        *,
        source: str = "sim_prng",
        utc_ts_ms: Optional[int] = None,
    ) -> Path:
        """Append one verbatim JSON line to YYYY-MM-DD.ndjson before any downstream processing."""
        received_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        ts_for_day = utc_ts_ms if utc_ts_ms is not None else received_ms
        target = self.path_for_day(self._date_str(ts_for_day))
        envelope = {
            "receivedUtcTsMs": received_ms,
            "source": source,
            "payload": payload,
        }
        line = json.dumps(envelope, separators=(",", ":"), ensure_ascii=True) + "\n"
        with self._lock:
            with target.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
            self._dirty_files.add(target)
        return target

    def pop_dirty_files(self) -> list[Path]:
        """Return and clear the set of modified raw files awaiting R2 sync."""
        with self._lock:
            files = sorted(self._dirty_files)
            self._dirty_files.clear()
            return files

    def iter_lines(self, path: Path) -> Iterator[Dict[str, Any]]:
        """Yield parsed NDJSON records from a raw capture file for replay/recovery."""
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                yield json.loads(stripped)
