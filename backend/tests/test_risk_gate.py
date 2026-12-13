"""Dynamic non-latching daily-loss lock/unlock and order size validation tests."""

from __future__ import annotations

from backend.config import get_contract
from backend.engine.risk_gate import RiskRules, derive_lock_reason, is_daily_loss_locked, validate_order


def test_dynamic_daily_loss_lock_and_immediate_unlock() -> None:
    contract = get_contract("BTCUSD")
    rules = RiskRules(dailyLossEnabled=True, dailyLossLimit=2500.0, maxPositionSize=5.0)

    # Healthy daily P&L -> unlocked
    assert not is_daily_loss_locked(rules, -1200.0)
    assert derive_lock_reason(risk_rules=rules, daily_pnl=-1200.0) == "NONE"

    # Breaching dailyLossLimit -> DAILY_LOSS blocks order
    assert is_daily_loss_locked(rules, -2500.0)
    ok, msg, reason = validate_order(
        contract=contract, qty=0.25, current_symbol_qty=0.0, risk_rules=rules, daily_pnl=-2600.0
    )
    assert not ok
    assert reason == "DAILY_LOSS"
    assert "DAILY_LOSS" in (msg or "")

    # Raising dailyLossLimit immediately unlocks without sticky latch
    rules.dailyLossLimit = 3000.0
    ok2, msg2, reason2 = validate_order(
        contract=contract, qty=0.25, current_symbol_qty=0.0, risk_rules=rules, daily_pnl=-2600.0
    )
    assert ok2 is True
    assert msg2 is None
    assert reason2 == "NONE"

    # Lower limit again -> re-locks, then toggling dailyLossEnabled=False unlocks immediately
    rules.dailyLossLimit = 2000.0
    assert derive_lock_reason(risk_rules=rules, daily_pnl=-2600.0) == "DAILY_LOSS"
    rules.dailyLossEnabled = False
    ok3, _, reason3 = validate_order(
        contract=contract, qty=0.25, current_symbol_qty=0.0, risk_rules=rules, daily_pnl=-2600.0
    )
    assert ok3 is True
    assert reason3 == "NONE"


def test_max_position_size_and_lot_step_validation() -> None:
    contract = get_contract("BTCUSD")
    rules = RiskRules(dailyLossEnabled=True, dailyLossLimit=2500.0, maxPositionSize=2.0)

    # Exceeds maxPositionSize
    ok, msg, _ = validate_order(
        contract=contract, qty=1.5, current_symbol_qty=1.0, risk_rules=rules, daily_pnl=0.0
    )
    assert not ok
    assert "maxPositionSize" in (msg or "")

    # Violates lotStep (0.01 BTC)
    ok2, msg2, _ = validate_order(
        contract=contract, qty=0.003, current_symbol_qty=0.0, risk_rules=rules, daily_pnl=0.0
    )
    assert not ok2
    assert "lotStep" in (msg2 or "")
