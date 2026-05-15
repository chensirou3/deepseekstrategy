from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class RiskDecision:
    permission: str
    max_position_fraction: float
    reason: str
    hard_constraints_triggered: tuple[str, ...]

    @property
    def allowed(self) -> bool:
        return self.permission == "allow"


def _is_true(value: Any) -> bool:
    if value is None:
        return False
    try:
        return bool(value)
    except Exception:
        return False


def _as_float(value: Any, default: float = math.nan) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def check_entry(
    row: Any,
    config: dict,
    desired_position_fraction: float,
    *,
    confidence: float | None = None,
    current_position_fraction: float = 0.0,
    cooldown_bars_remaining: int = 0,
) -> RiskDecision:
    risk = config.get("risk", {})
    max_position = float(risk.get("max_position_fraction", 0.2))
    constraints: list[str] = []

    if desired_position_fraction == 0:
        return RiskDecision("allow", 0.0, "flat_or_exit", tuple())

    is_entry_or_increase = (
        desired_position_fraction * current_position_fraction < 0
        or abs(desired_position_fraction) > abs(current_position_fraction)
    )

    if is_entry_or_increase and cooldown_bars_remaining > 0:
        constraints.append("entry_cooldown_active")

    min_confidence = float(risk.get("min_confidence_for_entry", 0.0))
    if is_entry_or_increase and min_confidence > 0:
        confidence_value = _as_float(confidence, default=math.nan)
        if math.isnan(confidence_value) or confidence_value < min_confidence:
            constraints.append("confidence_below_entry_minimum")

    if not bool(config.get("execution", {}).get("allow_short", False)) and desired_position_fraction < 0:
        constraints.append("short_not_allowed")

    if bool(risk.get("require_tradable_after_gap", True)) and "tradable_after_gap" in row and not _is_true(row["tradable_after_gap"]):
        constraints.append("not_tradable_after_gap")

    if bool(risk.get("block_entry_after_gap", True)) and "is_gap_from_previous" in row and _is_true(row["is_gap_from_previous"]):
        constraints.append("entry_blocked_after_gap")

    atr_pct = _as_float(row.get("atr_pct") if hasattr(row, "get") else row["atr_pct"], default=math.nan)
    max_atr_pct = float(risk.get("max_atr_pct_for_entry", 0.08))
    if not math.isnan(atr_pct) and atr_pct > max_atr_pct:
        constraints.append("atr_pct_too_high")

    if constraints:
        return RiskDecision("deny", 0.0, ";".join(constraints), tuple(constraints))

    signed_cap = math.copysign(min(abs(desired_position_fraction), max_position), desired_position_fraction)
    return RiskDecision("allow", signed_cap, "allowed", tuple())


def block_cross_gap_pnl(row: Any, config: dict) -> bool:
    risk = config.get("risk", {})
    if not bool(risk.get("block_cross_gap_pnl", True)):
        return False
    if "is_gap_from_previous" not in row:
        return False
    return _is_true(row["is_gap_from_previous"])
