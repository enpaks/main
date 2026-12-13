"""Dynamic non-latching risk gate and order validator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from backend.config import ContractSpec, LockReason


@dataclass
class RiskRules:
    dailyLossEnabled: bool = True
    dailyLossLimit: float = 2500.0
    maxPositionSize: float = 10.0
    volatilityScale: float = 1.0
    newsFrequency: float = 0.35

    def to_dict(self) -> Dict[str, object]:
        return {
            "dailyLossEnabled": bool(self.dailyLossEnabled),
            "dailyLossLimit": float(self.dailyLossLimit),
            "maxPositionSize": float(self.maxPositionSize),
            "volatilityScale": float(self.volatilityScale),
            "newsFrequency": float(self.newsFrequency),
        }


def is_daily_loss_locked(risk_rules: RiskRules, daily_pnl: float) -> bool:
    """Strictly dynamic daily-loss derivation: no sticky boolean latch is permitted."""
    return bool(risk_rules.dailyLossEnabled) and (float(daily_pnl) <= -abs(float(risk_rules.dailyLossLimit)))


def derive_lock_reason(
    *,
    risk_rules: RiskRules,
    daily_pnl: float,
    is_paused: bool = False,
    is_feed_stale: bool = False,
) -> LockReason:
    """Purely derive lockReason on every tick and SETTINGS mutation."""
    if is_daily_loss_locked(risk_rules, daily_pnl):
        return "DAILY_LOSS"
    if is_feed_stale:
        return "FEED_STALE"
    if is_paused:
        return "SIM_PAUSED"
    return "NONE"


def validate_order(
    *,
    contract: ContractSpec,
    qty: float,
    current_symbol_qty: float,
    risk_rules: RiskRules,
    daily_pnl: float,
    is_paused: bool = False,
    is_feed_stale: bool = False,
) -> Tuple[bool, Optional[str], LockReason]:
    """Validate order submission dynamically against lockReason, lotStep, and maxPositionSize."""
    lock_reason = derive_lock_reason(
        risk_rules=risk_rules,
        daily_pnl=daily_pnl,
        is_paused=is_paused,
        is_feed_stale=is_feed_stale,
    )
    if lock_reason != "NONE":
        return False, f"Order blocked: lockReason={lock_reason}", lock_reason
    if qty <= 0:
        return False, "Quantity must be positive", lock_reason
    if risk_rules.maxPositionSize > 0 and (abs(current_symbol_qty) + qty) > risk_rules.maxPositionSize + 1e-9:
        return (
            False,
            f"Order exceeds maxPositionSize ({risk_rules.maxPositionSize})",
            lock_reason,
        )
    steps = qty / contract.lotStep
    if abs(steps - round(steps)) > 1e-6:
        return False, f"Quantity {qty} must be a multiple of lotStep {contract.lotStep}", lock_reason
    return True, None, lock_reason
