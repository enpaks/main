"""Environment configuration, Bitcoin-only ContractSpec registry, and Cloudflare R2 settings."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal

from pydantic import BaseModel, Field

AssetClass = Literal["crypto", "commodity", "fx", "rates"]
VenueType = Literal["simulated", "spot_crypto", "futures", "cfd", "spot_fx"]
Timeframe = Literal["15m", "1h", "4h", "1d", "1w"]
DataSource = Literal["sim_prng", "crypto_rest", "dukascopy", "mt5", "oanda", "ibkr"]
IntergesticMode = Literal["SIMULATED", "REPLAY", "LIVE_WS"]
LockReason = Literal["NONE", "DAILY_LOSS", "FEED_STALE", "SIM_PAUSED"]

AUG_2026_UTC_MS = 1785542400000  # 2026-08-01T00:00:00Z
TIMEFRAME_MS: Dict[str, int] = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
    "1w": 7 * 24 * 60 * 60 * 1000,
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = PROJECT_ROOT / "schemas" / "intergestic_shared_v1.0.0.json"
DEFAULT_SYMBOL = "BTCUSD"


class ContractSpec(BaseModel):
    """Canonical instrument specification segregating spot crypto and futures/perpetual venues."""

    symbol: str
    displayName: str
    assetClass: AssetClass
    venueType: VenueType
    tickSize: float = Field(gt=0)
    pointValue: float = Field(gt=0)
    lotStep: float = Field(gt=0)
    quoteCurrency: str
    initialPrice: float = Field(gt=0, default=100000.0)
    annualizedVol: float = Field(gt=0, default=0.58)

    def snap_price(self, price: float) -> float:
        """Snap price cleanly to tickSize."""
        steps = round(price / self.tickSize)
        decimals = max(0, len(f"{self.tickSize:.10f}".rstrip("0").split(".")[-1]))
        return round(steps * self.tickSize, decimals)

    def to_schema_dict(self) -> dict:
        """Return fields matching ContractSpec in intergestic_shared_v1.0.0.json."""
        return {
            "symbol": self.symbol,
            "displayName": self.displayName,
            "assetClass": self.assetClass,
            "venueType": self.venueType,
            "tickSize": self.tickSize,
            "pointValue": self.pointValue,
            "lotStep": self.lotStep,
            "quoteCurrency": self.quoteCurrency,
        }


def build_default_contracts() -> Dict[str, ContractSpec]:
    """Build Bitcoin-only ContractSpec registry segregating Spot vs Perpetual Futures."""
    specs: List[ContractSpec] = [
        ContractSpec(
            symbol="BTCUSD",
            displayName="Bitcoin Spot",
            assetClass="crypto",
            venueType="spot_crypto",
            tickSize=0.50,
            pointValue=1.0,
            lotStep=0.01,
            quoteCurrency="USD",
            initialPrice=108450.00,
            annualizedVol=0.58,
        ),
        ContractSpec(
            symbol="BTC_PERP",
            displayName="Bitcoin Perp",
            assetClass="crypto",
            venueType="futures",
            tickSize=0.50,
            pointValue=1.0,
            lotStep=0.01,
            quoteCurrency="USD",
            initialPrice=108520.00,
            annualizedVol=0.60,
        ),
    ]
    return {spec.symbol: spec for spec in specs}


CONTRACT_REGISTRY: Dict[str, ContractSpec] = build_default_contracts()


def get_contract(symbol: str) -> ContractSpec:
    """Lookup ContractSpec by canonical symbol."""
    if symbol not in CONTRACT_REGISTRY:
        raise KeyError(f"Unknown symbol: {symbol}")
    return CONTRACT_REGISTRY[symbol]


def load_shared_schema() -> dict:
    """Load schemas/intergestic_shared_v1.0.0.json."""
    with SCHEMA_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass(frozen=True)
class R2Config:
    """Cloudflare R2 S3-compatible object storage configuration."""

    bucket_name: str = "intergestic-data"
    account_id: str = ""
    endpoint_url: str = ""
    access_key_id: str = ""
    secret_access_key: str = ""

    @property
    def is_configured(self) -> bool:
        return bool(
            self.bucket_name
            and self.endpoint_url
            and "<account_id>" not in self.endpoint_url
            and self.access_key_id
            and self.secret_access_key
        )


@dataclass(frozen=True)
class Settings:
    """Application runtime configuration loaded from environment variables."""

    mode: IntergesticMode = "SIMULATED"
    host: str = "0.0.0.0"
    port: int = 8765
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    prng_seed: int = 20260801
    bar_close_buffer_sec: int = 3
    r2: R2Config = field(default_factory=R2Config)
    oanda_api_key: str = ""
    oanda_account_id: str = ""
    oanda_env: str = "practice"
    ai_analyzer_api_key: str = ""
    ai_analyzer_model: str = ""
    ai_analyzer_timeout_sec: int = 20

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def parquet_dir(self) -> Path:
        return self.data_dir / "parquet"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    def ensure_dirs(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.parquet_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    """Load Settings from process environment variables with safe defaults."""
    mode_raw = os.getenv("INTERGESTIC_MODE", "SIMULATED").upper()
    if mode_raw not in ("SIMULATED", "REPLAY", "LIVE_WS"):
        mode_raw = "SIMULATED"

    port_str = os.getenv("PORT") or os.getenv("INTERGESTIC_PORT", "8765")
    data_dir_str = os.getenv("INTERGESTIC_DATA_DIR", str(PROJECT_ROOT / "data"))
    data_dir = Path(data_dir_str)
    if not data_dir.is_absolute():
        data_dir = (PROJECT_ROOT / data_dir).resolve()

    buffer_sec = int(os.getenv("INTERGESTIC_BAR_CLOSE_BUFFER_SEC", "3"))
    buffer_sec = max(2, min(5, buffer_sec))

    account_id = os.getenv("R2_ACCOUNT_ID", "").strip()
    endpoint = os.getenv("R2_ENDPOINT_URL", "").strip()
    if not endpoint and account_id:
        endpoint = f"https://{account_id}.r2.cloudflarestorage.com"

    r2_cfg = R2Config(
        bucket_name=os.getenv("R2_BUCKET_NAME", "intergestic-data").strip() or "intergestic-data",
        account_id=account_id,
        endpoint_url=endpoint,
        access_key_id=os.getenv("R2_ACCESS_KEY_ID", "").strip(),
        secret_access_key=os.getenv("R2_SECRET_ACCESS_KEY", "").strip(),
    )

    return Settings(
        mode=mode_raw,  # type: ignore[arg-type]
        host=os.getenv("INTERGESTIC_HOST", "0.0.0.0"),
        port=int(port_str),
        data_dir=data_dir,
        prng_seed=int(os.getenv("INTERGESTIC_PRNG_SEED", "20260801")),
        bar_close_buffer_sec=buffer_sec,
        r2=r2_cfg,
        oanda_api_key=os.getenv("OANDA_API_KEY", "").strip(),
        oanda_account_id=os.getenv("OANDA_ACCOUNT_ID", "").strip(),
        oanda_env=os.getenv("OANDA_ENV", "practice").strip(),
        ai_analyzer_api_key=os.getenv("AI_ANALYZER_API_KEY", "").strip(),
        ai_analyzer_model=os.getenv("AI_ANALYZER_MODEL", "").strip(),
        ai_analyzer_timeout_sec=int(os.getenv("AI_ANALYZER_TIMEOUT_SEC", "20")),
    )
