"""Deduplicated partitioned Parquet OHLCV writer with quality gate & DST/gap detection."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from backend.config import TIMEFRAME_MS
from backend.ingestion.raw_logger import RawWireLogger

logger = logging.getLogger(__name__)

PARQUET_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("timeframe", pa.string()),
        ("utcTsMs", pa.int64()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("source", pa.string()),
    ]
)


@dataclass
class QualityReport:
    accepted: int = 0
    rejected: int = 0
    deduplicated: int = 0
    dst_gap_flags: List[Dict[str, object]] = field(default_factory=list)
    written_files: List[Path] = field(default_factory=list)


def validate_and_normalize_bar(record: Dict) -> Optional[Dict]:
    """Validate OHLCV invariants and normalize utcTsMs to integer UTC epoch ms."""
    try:
        symbol = str(record["symbol"]).strip()
        timeframe = str(record["timeframe"]).strip()
        if timeframe not in TIMEFRAME_MS or not symbol:
            return None

        raw_ts = record["utcTsMs"]
        if isinstance(raw_ts, str):
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            utc_ts_ms = int(dt.astimezone(timezone.utc).timestamp() * 1000)
        else:
            utc_ts_ms = int(raw_ts)

        o = float(record["open"])
        h = float(record["high"])
        l = float(record["low"])
        c = float(record["close"])
        v = float(record["volume"])
        source = str(record.get("source", "sim_prng"))
    except (KeyError, TypeError, ValueError):
        return None

    # Enforce strict OHLCV invariants
    if not (l <= o <= h and l <= c <= h and l <= h and v >= 0.0):
        logger.warning(
            "Rejected bar violating OHLCV invariants: symbol=%s tf=%s ts=%s o=%s h=%s l=%s c=%s v=%s",
            symbol,
            timeframe,
            utc_ts_ms,
            o,
            h,
            l,
            c,
            v,
        )
        return None

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "utcTsMs": utc_ts_ms,
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": v,
        "source": source,
    }


def detect_dst_or_interval_gaps(bars: List[Dict]) -> List[Dict[str, object]]:
    """Flag delta(utcTsMs) deviations outside expected interval or standard weekend closure."""
    flags: List[Dict[str, object]] = []
    if len(bars) < 2:
        return flags

    ordered = sorted(bars, key=lambda r: r["utcTsMs"])
    tf = ordered[0]["timeframe"]
    expected = TIMEFRAME_MS[tf]
    for prev, curr in zip(ordered, ordered[1:]):
        delta = curr["utcTsMs"] - prev["utcTsMs"]
        if delta == expected:
            continue
        prev_dt = datetime.fromtimestamp(prev["utcTsMs"] / 1000.0, tz=timezone.utc)
        curr_dt = datetime.fromtimestamp(curr["utcTsMs"] / 1000.0, tz=timezone.utc)
        # Allow scheduled weekend session gaps (Friday -> Sunday/Monday)
        is_weekend_gap = prev_dt.weekday() == 4 and curr_dt.weekday() in (6, 0) and delta <= 72 * 3600 * 1000
        if not is_weekend_gap:
            flags.append(
                {
                    "symbol": curr["symbol"],
                    "timeframe": tf,
                    "prevUtcTsMs": prev["utcTsMs"],
                    "currUtcTsMs": curr["utcTsMs"],
                    "deltaMs": delta,
                    "expectedMs": expected,
                }
            )
    return flags


class ParquetStore:
    """Writes deduplicated OHLCV bars partitioned by symbol/timeframe/year."""

    def __init__(self, parquet_dir: Path) -> None:
        self.parquet_dir = Path(parquet_dir)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)

    def partition_path(self, symbol: str, timeframe: str, year: int) -> Path:
        return self.parquet_dir / f"symbol={symbol}" / f"timeframe={timeframe}" / f"part-{year}.parquet"

    def write_bars(self, records: Iterable[Dict]) -> QualityReport:
        """Validate, deduplicate on (symbol, timeframe, utcTsMs), flag gaps, and persist Parquet."""
        report = QualityReport()
        grouped: Dict[Tuple[str, str, int], List[Dict]] = {}

        for raw in records:
            clean = validate_and_normalize_bar(raw)
            if clean is None:
                report.rejected += 1
                continue
            report.accepted += 1
            year = datetime.fromtimestamp(clean["utcTsMs"] / 1000.0, tz=timezone.utc).year
            grouped.setdefault((clean["symbol"], clean["timeframe"], year), []).append(clean)

        for (symbol, timeframe, year), batch in grouped.items():
            path = self.partition_path(symbol, timeframe, year)
            path.parent.mkdir(parents=True, exist_ok=True)

            incoming_df = pd.DataFrame(batch)
            if path.exists():
                existing_df = pd.read_parquet(path)
                combined = pd.concat([existing_df, incoming_df], ignore_index=True)
            else:
                combined = incoming_df

            before_dedup = len(combined)
            # Retain latest complete record on composite PK (symbol, timeframe, utcTsMs)
            combined = combined.drop_duplicates(
                subset=["symbol", "timeframe", "utcTsMs"], keep="last"
            ).sort_values("utcTsMs", ascending=True)
            report.deduplicated += before_dedup - len(combined)

            gap_flags = detect_dst_or_interval_gaps(combined.to_dict(orient="records"))
            report.dst_gap_flags.extend(gap_flags)

            table = pa.Table.from_pandas(combined, schema=PARQUET_SCHEMA, preserve_index=False)
            tmp_path = path.with_suffix(".parquet.tmp")
            pq.write_table(table, tmp_path, compression="snappy")
            tmp_path.replace(path)
            report.written_files.append(path)

        return report

    def quarantine_partition(self, symbol: str, timeframe: str, year: int) -> Optional[Path]:
        """Move a suspect Parquet partition into a quarantine folder before replay recovery."""
        src = self.partition_path(symbol, timeframe, year)
        if not src.exists():
            return None
        q_dir = self.parquet_dir / "_quarantine"
        q_dir.mkdir(parents=True, exist_ok=True)
        dst = q_dir / f"{symbol}_{timeframe}_part-{year}_{int(datetime.now(timezone.utc).timestamp())}.parquet"
        shutil.move(str(src), str(dst))
        return dst

    def replay_raw_ndjson(self, raw_path: Path) -> QualityReport:
        """Recover/rebuild Parquet partitions by replaying a raw daily .ndjson capture."""
        raw_logger = RawWireLogger(raw_path.parent)
        extracted: List[Dict] = []
        for entry in raw_logger.iter_lines(raw_path):
            payload = entry.get("payload", {})
            if isinstance(payload, dict) and {"symbol", "timeframe", "utcTsMs", "open", "high", "low", "close", "volume"} <= payload.keys():
                rec = dict(payload)
                rec.setdefault("source", entry.get("source", "sim_prng"))
                extracted.append(rec)
        return self.write_bars(extracted)
