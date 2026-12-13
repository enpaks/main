"""DuckDB analytical repository mounting partitioned Parquet OHLCV views."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import pandas as pd


class DuckDbRepo:
    """Fast DuckDB slice queries over partitioned Parquet OHLCV files."""

    def __init__(self, parquet_dir: Path) -> None:
        self.parquet_dir = Path(parquet_dir)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)

    def _parquet_files(self) -> List[Path]:
        return sorted(
            p for p in self.parquet_dir.rglob("*.parquet") if "_quarantine" not in p.parts
        )

    def _connect_with_view(self) -> Optional[duckdb.DuckDBPyConnection]:
        files = self._parquet_files()
        if not files:
            return None
        con = duckdb.connect(database=":memory:")
        glob_pattern = str(self.parquet_dir / "symbol=*" / "timeframe=*" / "*.parquet")
        con.execute(
            f"""
            CREATE OR REPLACE VIEW ohlcv_bars AS
            SELECT symbol, timeframe, CAST(utcTsMs AS BIGINT) AS utcTsMs,
                   open, high, low, close, volume, source
            FROM read_parquet('{glob_pattern}', hive_partitioning=false)
            """
        )
        return con

    def query_bars(
        self,
        symbol: str,
        timeframe: str,
        start_utc_ms: Optional[int] = None,
        end_utc_ms: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Query deduplicated bars sorted ascending by utcTsMs."""
        con = self._connect_with_view()
        if con is None:
            return pd.DataFrame(
                columns=["symbol", "timeframe", "utcTsMs", "open", "high", "low", "close", "volume", "source"]
            )
        try:
            clauses = ["symbol = ?", "timeframe = ?"]
            params: List[object] = [symbol, timeframe]
            if start_utc_ms is not None:
                clauses.append("utcTsMs >= ?")
                params.append(int(start_utc_ms))
            if end_utc_ms is not None:
                clauses.append("utcTsMs <= ?")
                params.append(int(end_utc_ms))

            where_sql = " AND ".join(clauses)
            if limit is not None:
                sql = f"""
                    SELECT * FROM (
                        SELECT * FROM ohlcv_bars
                        WHERE {where_sql}
                        ORDER BY utcTsMs DESC
                        LIMIT {int(limit)}
                    ) sub
                    ORDER BY utcTsMs ASC
                """
            else:
                sql = f"SELECT * FROM ohlcv_bars WHERE {where_sql} ORDER BY utcTsMs ASC"

            return con.execute(sql, params).fetchdf()
        finally:
            con.close()

    def count_bars(self, symbol: Optional[str] = None, timeframe: Optional[str] = None) -> int:
        con = self._connect_with_view()
        if con is None:
            return 0
        try:
            clauses = []
            params: List[object] = []
            if symbol is not None:
                clauses.append("symbol = ?")
                params.append(symbol)
            if timeframe is not None:
                clauses.append("timeframe = ?")
                params.append(timeframe)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            row = con.execute(f"SELECT COUNT(*) FROM ohlcv_bars {where_sql}", params).fetchone()
            return int(row[0]) if row else 0
        finally:
            con.close()

    def latest_bar(self, symbol: str, timeframe: str) -> Optional[Dict]:
        df = self.query_bars(symbol, timeframe, limit=1)
        if df.empty:
            return None
        return df.iloc[-1].to_dict()
