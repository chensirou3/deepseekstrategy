from __future__ import annotations

from copy import deepcopy
from typing import Any


def initial_memory_state(symbols: list[str]) -> dict[str, Any]:
    return {
        "schema_version": "layered_memory_v1",
        "portfolio_memory": {
            "market_regime": "unknown",
            "dominant_theme": "none",
            "recent_portfolio_behavior": "no prior decisions",
            "risk_note": "memory initialized",
            "last_supervisor_summary": "none",
        },
        "symbol_memory": {
            symbol: {
                "bias": "unknown",
                "bias_confidence": 0.0,
                "last_action": "none",
                "last_action_reason": "no prior decision",
                "position_thesis": "",
                "invalidation_condition": "",
                "watch_levels": [],
                "risk_note": "",
                "bars_since_entry": 0,
                "bars_since_last_action": 0,
                "current_position_fraction": 0.0,
                "last_target_position_fraction": 0.0,
                "last_step_return_contribution": 0.0,
            }
            for symbol in symbols
        },
        "recent_decision_memory": [],
        "event_memory": {},
    }


def merge_memory_state(
    memory_before: dict[str, Any] | None,
    model_update: dict[str, Any] | None,
    *,
    symbols: list[str],
    timestamp: str,
    decisions: list[dict[str, Any]],
    positions_before: dict[str, float],
    positions_after: dict[str, float],
    position_age_before: dict[str, int],
    equity_after: float,
    net_return: float,
    total_exposure_after: float,
    return_contributions: dict[str, float],
    max_recent: int = 5,
    text_limit: int = 360,
) -> dict[str, Any]:
    memory = deepcopy(memory_before) if isinstance(memory_before, dict) else initial_memory_state(symbols)
    memory.setdefault("schema_version", "layered_memory_v1")
    memory.setdefault("portfolio_memory", {})
    memory.setdefault("symbol_memory", {})
    memory.setdefault("recent_decision_memory", [])
    memory.setdefault("event_memory", {})

    update = model_update if isinstance(model_update, dict) else {}
    portfolio_update = update.get("portfolio_memory") if isinstance(update.get("portfolio_memory"), dict) else {}
    _merge_limited(memory["portfolio_memory"], portfolio_update, text_limit=text_limit)

    symbol_updates = update.get("symbol_memory_updates")
    if not isinstance(symbol_updates, dict):
        symbol_updates = {}

    by_symbol = {str(row.get("symbol", "")).upper(): row for row in decisions if isinstance(row, dict)}
    changed_symbols: list[str] = []
    action_counts: dict[str, int] = {}
    for symbol in symbols:
        symbol_mem = memory["symbol_memory"].setdefault(symbol, {})
        symbol_update = symbol_updates.get(symbol) if isinstance(symbol_updates.get(symbol), dict) else {}
        _merge_limited(symbol_mem, symbol_update, text_limit=text_limit)

        decision = by_symbol.get(symbol, {})
        action_taken = str(decision.get("action_taken") or "hold")
        side = str(decision.get("side") or "hold")
        target = _as_float(positions_after.get(symbol), 0.0)
        current = _as_float(positions_before.get(symbol), 0.0)
        changed = abs(target - current) > 1e-12
        if changed:
            changed_symbols.append(symbol)
        action_counts[action_taken] = action_counts.get(action_taken, 0) + 1

        previous_since_action = int(_as_float(symbol_mem.get("bars_since_last_action"), 0.0))
        symbol_mem["last_action"] = action_taken
        symbol_mem["last_side"] = side
        symbol_mem["last_confidence"] = _as_float(decision.get("confidence"), 0.0)
        symbol_mem["last_action_reason"] = _trim(str(decision.get("thesis") or ""), text_limit)
        symbol_mem["previous_position_fraction"] = current
        symbol_mem["current_position_fraction"] = target
        symbol_mem["last_target_position_fraction"] = target
        symbol_mem["bars_since_entry"] = _next_age(current, target, int(position_age_before.get(symbol, 0)))
        symbol_mem["bars_since_last_action"] = 0 if changed else previous_since_action + 1
        symbol_mem["last_step_return_contribution"] = _as_float(return_contributions.get(symbol), 0.0)
        symbol_mem["last_updated_at"] = timestamp
        if target <= 1e-12:
            symbol_mem["position_thesis"] = _trim(str(symbol_update.get("position_thesis") or ""), text_limit)

        _limit_symbol_memory(symbol_mem, text_limit=text_limit)

    summary = {
        "timestamp": timestamp,
        "changed_symbols": changed_symbols,
        "action_counts": action_counts,
        "total_exposure_after": float(total_exposure_after),
        "equity_after": float(equity_after),
        "net_return_since_previous": float(net_return),
        "symbol_actions": [
            {
                "symbol": str(row.get("symbol")),
                "side": str(row.get("side")),
                "action_taken": str(row.get("action_taken")),
                "target_position_fraction": _as_float(row.get("approved_position_fraction"), 0.0),
                "confidence": _as_float(row.get("confidence"), 0.0),
            }
            for row in decisions
            if isinstance(row, dict)
        ],
    }
    recent = memory["recent_decision_memory"]
    if not isinstance(recent, list):
        recent = []
    recent.append(summary)
    memory["recent_decision_memory"] = recent[-max(1, int(max_recent)):]

    portfolio = memory["portfolio_memory"]
    portfolio["last_updated_at"] = timestamp
    portfolio["last_step_net_return"] = float(net_return)
    portfolio["equity_after"] = float(equity_after)
    portfolio["total_exposure_after"] = float(total_exposure_after)
    portfolio["recent_changed_symbols"] = changed_symbols
    portfolio["recent_action_counts"] = action_counts
    _limit_portfolio_memory(portfolio, text_limit=text_limit)
    return memory


def _merge_limited(target: dict[str, Any], update: dict[str, Any], *, text_limit: int) -> None:
    for key, value in update.items():
        if isinstance(value, str):
            target[str(key)] = _trim(value, text_limit)
        elif isinstance(value, list):
            target[str(key)] = [_trim(str(item), text_limit // 2) for item in value[:5]]
        elif isinstance(value, dict):
            target[str(key)] = {str(k): _trim(str(v), text_limit // 2) for k, v in list(value.items())[:10]}
        elif isinstance(value, (int, float, bool)) or value is None:
            target[str(key)] = value
        else:
            target[str(key)] = _trim(str(value), text_limit)


def _limit_portfolio_memory(memory: dict[str, Any], *, text_limit: int) -> None:
    for key in [
        "market_regime",
        "dominant_theme",
        "recent_portfolio_behavior",
        "risk_note",
        "last_supervisor_summary",
    ]:
        if key in memory and memory[key] is not None:
            memory[key] = _trim(str(memory[key]), text_limit)


def _limit_symbol_memory(memory: dict[str, Any], *, text_limit: int) -> None:
    for key in [
        "bias",
        "last_action_reason",
        "position_thesis",
        "invalidation_condition",
        "risk_note",
    ]:
        if key in memory and memory[key] is not None:
            memory[key] = _trim(str(memory[key]), text_limit)
    watch_levels = memory.get("watch_levels")
    if isinstance(watch_levels, list):
        memory["watch_levels"] = [_trim(str(item), text_limit // 2) for item in watch_levels[:3]]


def _next_age(current: float, target: float, age_before: int) -> int:
    if target <= 1e-12:
        return 0
    if current > 1e-12:
        return age_before + 1
    return 1


def _trim(value: str, limit: int) -> str:
    value = " ".join(value.split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)] + "..."


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default
