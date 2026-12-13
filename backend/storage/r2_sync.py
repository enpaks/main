"""Cloudflare R2 (intergestic-data) S3-compatible startup hydration and shutdown/batch sync."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import boto3
from botocore.config import Config as BotoConfig

from backend.config import R2Config

logger = logging.getLogger(__name__)


class R2SyncManager:
    """Syncs local data/{raw,parquet,reports} with Cloudflare R2 bucket intergestic-data."""

    def __init__(
        self,
        r2_config: R2Config,
        data_dir: Path,
        s3_client: Optional[Any] = None,
    ) -> None:
        self.r2_config = r2_config
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._client = s3_client
        self.last_sync_utc_ms: Optional[int] = None
        self.uploaded_count: int = 0
        self.downloaded_count: int = 0
        self.last_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self._client is not None or self.r2_config.is_configured

    def _get_client(self) -> Optional[Any]:
        if self._client is not None:
            return self._client
        if not self.r2_config.is_configured:
            return None
        self._client = boto3.client(
            "s3",
            endpoint_url=self.r2_config.endpoint_url,
            aws_access_key_id=self.r2_config.access_key_id,
            aws_secret_access_key=self.r2_config.secret_access_key,
            region_name="auto",
            config=BotoConfig(retries={"max_attempts": 3, "mode": "standard"}),
        )
        return self._client

    def to_r2_key(self, local_path: Path) -> str:
        rel = Path(local_path).resolve().relative_to(self.data_dir.resolve())
        return rel.as_posix()

    def hydrate_from_r2(self, prefixes: Iterable[str] = ("parquet/", "raw/", "reports/")) -> int:
        """Download existing Parquet partitions, raw logs, and reports from R2 on container start."""
        client = self._get_client()
        if client is None:
            return 0
        downloaded = 0
        try:
            for prefix in prefixes:
                paginator = client.get_paginator("list_objects_v2")
                for page in paginator.paginate(Bucket=self.r2_config.bucket_name, Prefix=prefix):
                    for obj in page.get("Contents", []):
                        key = obj["Key"]
                        if key.endswith("/"):
                            continue
                        local_path = self.data_dir / key
                        local_path.parent.mkdir(parents=True, exist_ok=True)
                        client.download_file(self.r2_config.bucket_name, key, str(local_path))
                        downloaded += 1
            self.downloaded_count += downloaded
            self.last_sync_utc_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            self.last_error = None
        except Exception as exc:
            self.last_error = str(exc)
            logger.exception("R2 hydrate failed for bucket %s: %s", self.r2_config.bucket_name, exc)
        return downloaded

    def upload_files(self, files: Iterable[Path]) -> List[str]:
        """Upload specific modified local files back to R2 bucket intergestic-data."""
        client = self._get_client()
        if client is None:
            return []
        uploaded_keys: List[str] = []
        try:
            for file_path in files:
                p = Path(file_path)
                if not p.exists() or not p.is_file():
                    continue
                key = self.to_r2_key(p)
                client.upload_file(str(p), self.r2_config.bucket_name, key)
                uploaded_keys.append(key)
            if uploaded_keys:
                self.uploaded_count += len(uploaded_keys)
                self.last_sync_utc_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
                self.last_error = None
        except Exception as exc:
            self.last_error = str(exc)
            logger.exception("R2 upload failed for bucket %s: %s", self.r2_config.bucket_name, exc)
        return uploaded_keys

    def sync_all_local(self) -> List[str]:
        """Flush all local raw NDJSON, Parquet partitions, and reports to R2 on graceful shutdown."""
        candidates: List[Path] = []
        for subdir, pattern in (("raw", "*.ndjson"), ("parquet", "*.parquet"), ("reports", "*.json")):
            root = self.data_dir / subdir
            if root.exists():
                candidates.extend(
                    p for p in root.rglob(pattern) if "_quarantine" not in p.parts
                )
        return self.upload_files(candidates)

    def status(self) -> Dict[str, Any]:
        return {
            "bucket": self.r2_config.bucket_name,
            "mode": "CONNECTED" if self.enabled else "LOCAL_ONLY",
            "uploadedCount": self.uploaded_count,
            "downloadedCount": self.downloaded_count,
            "lastSyncUtcMs": self.last_sync_utc_ms,
            "lastError": self.last_error,
        }
