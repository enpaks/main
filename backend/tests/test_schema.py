"""Schema v1.0.0 contract tests and Bitcoin-only venue segregation checks."""

from __future__ import annotations

import jsonschema
import pytest

from backend.config import (
    AUG_2026_UTC_MS,
    CONTRACT_REGISTRY,
    DEFAULT_SYMBOL,
    get_contract,
    load_shared_schema,
)


def _validate_def(def_name: str, instance: dict) -> None:
    schema = load_shared_schema()
    subschema = {"$schema": schema["$schema"], "$defs": schema["$defs"], "$ref": f"#/$defs/{def_name}"}
    jsonschema.validate(instance=instance, schema=subschema)


def test_all_default_contracts_are_bitcoin_only_and_valid() -> None:
    assert set(CONTRACT_REGISTRY.keys()) == {"BTCUSD", "BTC_PERP"}
    assert DEFAULT_SYMBOL == "BTCUSD"
    for forbidden in ("NQ", "SPX", "US100_CFD", "DAX"):
        assert forbidden not in CONTRACT_REGISTRY
    for spec in CONTRACT_REGISTRY.values():
        assert spec.assetClass == "crypto"
        _validate_def("ContractSpec", spec.to_schema_dict())


def test_btcusd_spot_and_btc_perp_are_distinct_venues() -> None:
    spot = get_contract("BTCUSD")
    perp = get_contract("BTC_PERP")
    assert spot.symbol != perp.symbol
    assert spot.venueType == "spot_crypto"
    assert perp.venueType == "futures"


def test_ohlcv_bar_record_schema() -> None:
    bar = {
        "symbol": "BTCUSD",
        "timeframe": "15m",
        "utcTsMs": AUG_2026_UTC_MS,
        "open": 108400.0,
        "high": 108650.0,
        "low": 108200.0,
        "close": 108550.0,
        "volume": 342.5,
        "source": "sim_prng",
    }
    _validate_def("OhlcvBarRecord", bar)

    bad_bar = dict(bar, volume=-1.0)
    with pytest.raises(jsonschema.ValidationError):
        _validate_def("OhlcvBarRecord", bad_bar)


def test_analogue_and_cone_and_widget_schemas() -> None:
    analogue = {
        "analogueId": "BTCUSD-2023-04-12",
        "symbol": "BTCUSD",
        "anchorUtcTsMs": 1681257600000,
        "regimeTag": "UPTREND|NORMAL_VOL",
        "similarityScore": 0.87,
        "distance": 0.1494,
        "weight": 0.005,
        "status": "confirmed",
        "projectedHorizonBars": 5,
        "projectedPath": [0.1, 0.25, 0.4, 0.35, 0.55],
    }
    _validate_def("AnalogueItem", analogue)

    cone = {
        "symbol": "BTCUSD",
        "timeframe": "1d",
        "asOfUtcTsMs": AUG_2026_UTC_MS,
        "horizonBars": 5,
        "confidenceScore": 74,
        "empiricalCoverage90": 0.90,
        "conformalAdjusted": False,
        "analogueCount": 200,
        "quantiles": {
            "p05": [104000.0, 103000.0, 102000.0, 101500.0, 101000.0],
            "p25": [107000.0, 106800.0, 106500.0, 106200.0, 106000.0],
            "p50": [108900.0, 109400.0, 110100.0, 110600.0, 111200.0],
            "p75": [110500.0, 111800.0, 112900.0, 113800.0, 114900.0],
            "p95": [113200.0, 115000.0, 117200.0, 119000.0, 121400.0],
        },
    }
    _validate_def("ForecastConePayload", cone)

    widget = {
        "id": "cone-btc-spot",
        "symbol": "BTCUSD",
        "axisSide": "right",
        "rect": {"x": 40, "y": 40, "w": 240, "h": 150},
        "horizonBars": 5,
        "showStopTp": True,
        "visible": True,
    }
    _validate_def("ConeBoxWidgetState", widget)


def test_terminal_session_state_and_ws_envelope_schemas() -> None:
    session = {
        "schemaVersion": 1,
        "sessionNumber": 30,
        "simClockUtcMs": AUG_2026_UTC_MS,
        "isPaused": False,
        "speedMultiplier": 1,
        "prng": {"algorithm": "mulberry32", "seed": 20260801, "stepCount": 0},
        "activeTab": "TERMINAL",
        "activeSymbol": "BTCUSD",
        "equity": 100000.0,
        "dailyPnl": 0.0,
        "lockReason": "NONE",
        "riskRules": {
            "dailyLossEnabled": True,
            "dailyLossLimit": 2500.0,
            "maxPositionSize": 5.0,
            "volatilityScale": 1.0,
            "newsFrequency": 0.35,
        },
        "contracts": [spec.to_schema_dict() for spec in CONTRACT_REGISTRY.values()],
        "positions": [],
        "coneBoxes": [
            {
                "id": "cone-btc-spot",
                "symbol": "BTCUSD",
                "axisSide": "right",
                "rect": {"x": 24, "y": 24, "w": 240, "h": 140},
                "horizonBars": 5,
                "showStopTp": True,
                "visible": True,
            }
        ],
        "journalEntries": [],
    }
    _validate_def("TerminalSessionState", session)

    for msg_type in [
        "bar_closed",
        "tick_update",
        "dom_snapshot",
        "cone_update",
        "analogues_update",
        "champion_challenger_report",
        "health_status",
    ]:
        env = {"type": msg_type, "utcTsMs": AUG_2026_UTC_MS, "payload": {"ok": True}}
        _validate_def("WsEnvelope", env)
