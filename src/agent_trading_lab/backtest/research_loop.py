from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from copy import deepcopy
import json
import math

import pandas as pd

from agent_trading_lab.agents.factory import build_technical_agent
from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.schemas import AgentState, ExecutionDraft, RiskGuardDecision
from agent_trading_lab.features.alignment import aligned_feature_path
from agent_trading_lab.features.technical import feature_path
from agent_trading_lab.labels.future_returns import label_path
from agent_trading_lab.memory.layered import initial_memory_state, merge_memory_state
from agent_trading_lab.risk.guard import check_entry

MARKET_COLUMNS = {"open", "high", "low", "close", "volume"}
IDENTITY_COLUMNS = {"timestamp", "symbol", "timeframe"}
LABEL_PREFIXES = ("future_", "mfe_", "mae_")


def _clean(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        item = value.item()
        if isinstance(item, pd.Timestamp):
            return item.isoformat()
        return item
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "item"):
        return _jsonable(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _parse_bound(value: str | None) -> pd.Timestamp | None:
    if not value:
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _periods_per_year(timeframe: str) -> float | None:
    mapping = {
        "15min": 365.0 * 24.0 * 4.0,
        "30min": 365.0 * 24.0 * 2.0,
        "1h": 365.0 * 24.0,
        "4h": 365.0 * 6.0,
        "1d": 365.0,
        "daily": 365.0,
    }
    return mapping.get(timeframe)


def _load_frame(
    config: dict,
    symbol: str,
    timeframe: str,
    context_timeframe: str,
    *,
    start: str | None = None,
    end: str | None = None,
    limit_rows: int = 0,
    stride: int = 1,
) -> pd.DataFrame:
    aligned_path = aligned_feature_path(config, symbol, timeframe, context_timeframe)
    if aligned_path.exists():
        df = pd.read_parquet(aligned_path)
    else:
        df = pd.read_parquet(feature_path(config, symbol, timeframe))

    labels = label_path(config, symbol, timeframe)
    if labels.exists():
        label_df = pd.read_parquet(labels)
        keep = [
            c for c in label_df.columns
            if c == "timestamp" or c.startswith(LABEL_PREFIXES)
        ]
        df = df.merge(label_df[keep], on="timestamp", how="left")

    df = df.sort_values("timestamp").reset_index(drop=True)
    if "is_gap_from_previous" in df.columns:
        df["future_is_gap_from_previous_1"] = df["is_gap_from_previous"].shift(-1).fillna(False)
    else:
        df["future_is_gap_from_previous_1"] = False

    start_ts = _parse_bound(start)
    end_ts = _parse_bound(end)
    if start_ts is not None:
        df = df[df["timestamp"] >= start_ts]
    if end_ts is not None:
        df = df[df["timestamp"] <= end_ts]

    required = ["ema_fast", "ema_slow", "macd_hist", "rsi", "atr_pct", "future_return_1"]
    df = df.dropna(subset=[c for c in required if c in df.columns]).copy()
    if stride > 1:
        df = df.iloc[::stride].copy()
    if limit_rows and limit_rows > 0:
        df = df.tail(limit_rows).copy()
    return df.reset_index(drop=True)


def _split_features(row: pd.Series, context_timeframe: str) -> tuple[dict[str, Any], dict[str, Any]]:
    prefix = f"context_{context_timeframe}_"
    technical: dict[str, Any] = {}
    context: dict[str, Any] = {}
    for col, value in row.items():
        if col in IDENTITY_COLUMNS or col in MARKET_COLUMNS:
            continue
        if col.startswith(LABEL_PREFIXES):
            continue
        if col in {"context_timestamp", "future_is_gap_from_previous_1"}:
            continue
        if col.startswith(prefix):
            context[col.removeprefix(prefix)] = _clean(value)
        elif not col.startswith("context_"):
            technical[col] = _clean(value)
    return technical, context


def _build_state(
    row_map: dict[str, pd.Series],
    positions: dict[str, float],
    position_age: dict[str, int],
    entry_cooldowns: dict[str, int],
    *,
    timestamp: pd.Timestamp,
    timeframe: str,
    context_timeframe: str,
    equity: float,
    total_exposure: float,
    memory_state: dict[str, Any] | None = None,
) -> AgentState:
    symbols: dict[str, Any] = {}
    cash_fraction = max(0.0, 1.0 - total_exposure)
    for symbol, row in row_map.items():
        technical, context = _split_features(row, context_timeframe)
        symbols[symbol] = {
            "timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
            "market": {c: _clean(row[c]) for c in MARKET_COLUMNS if c in row.index},
            "technical": technical,
            "context_technical": context or None,
            "events": None,
            "portfolio_stub": {
                "position_fraction": float(positions.get(symbol, 0.0)),
                "position_age_bars": int(position_age.get(symbol, 0)),
                "entry_cooldown_bars_remaining": int(entry_cooldowns.get(symbol, 0)),
                "cash_fraction": float(cash_fraction),
                "total_equity": float(equity),
                "total_exposure_fraction": float(total_exposure),
            },
        }
    payload = {
        "schema_version": "0.1",
        "mode": "research_loop_no_news",
        "primary_timeframe": timeframe,
        "context_timeframe": context_timeframe,
        "generated_at_data_time": pd.Timestamp(timestamp).isoformat(),
        "symbols": symbols,
        "memory": memory_state,
        "notes": [
            "historical research loop",
            "future labels are used only after decisions for evaluation",
            "news/events layer disabled",
        ],
    }
    return AgentState.model_validate(payload)


def _intent_target(intent_side: str, intent_target: float, current_position: float, *, allow_short: bool = False) -> float:
    if intent_side == "buy":
        return max(current_position, max(0.0, float(intent_target)))
    if intent_side == "sell":
        return min(current_position, min(0.0, float(intent_target))) if allow_short else 0.0
    if intent_side == "flat":
        return 0.0
    if intent_side == "reduce":
        if current_position < 0:
            return max(current_position, min(0.0, float(intent_target)))
        return min(current_position, max(0.0, float(intent_target)))
    return current_position


def _action_from_positions(current: float, target: float) -> str:
    eps = 1e-12
    if target > current + eps and target > 0:
        return "enter_or_increase_long"
    if target < current - eps and target < 0:
        return "enter_or_increase_short"
    if abs(target) < abs(current) - eps or (current * target < 0):
        return "exit_or_reduce"
    return "hold"


def _is_entry_or_increase(current: float, desired: float) -> bool:
    eps = 1e-12
    if abs(desired) <= eps:
        return False
    if current * desired < 0:
        return True
    return abs(desired) > abs(current) + eps


def _is_reduce_or_exit(current: float, target: float) -> bool:
    eps = 1e-12
    if abs(current) <= eps:
        return False
    if current * target < 0:
        return True
    return abs(target) < abs(current) - eps


def _safe_agent_name(agent_type: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in agent_type)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")


def _agent_usage(agent: Any) -> dict[str, Any]:
    return {
        "live_call_count": int(getattr(agent, "live_call_count", 0)),
        "cache_hit_count": int(getattr(agent, "cache_hit_count", 0)),
    }


def run_research_loop(
    config: dict,
    *,
    agent_type: str = "rule",
    symbols: list[str] | None = None,
    timeframe: str | None = None,
    context_timeframe: str | None = None,
    start: str | None = None,
    end: str | None = None,
    limit_rows: int = 0,
    stride: int = 1,
    experiment_id: str | None = None,
    progress_path: str | Path | None = None,
    progress_every: int = 25,
) -> dict[str, Path]:
    bt = config["backtest"]
    timeframe = timeframe or bt.get("timeframe", "1h")
    context_timeframe = context_timeframe or config.get("state", {}).get("context_timeframe", "4h")
    symbols = symbols or list(bt["symbols"])
    symbols = [str(s).upper() for s in symbols]

    execution = config.get("execution", {})
    risk = config.get("risk", {})
    initial_cash = float(execution.get("initial_cash", bt.get("initial_cash", 10000.0)))
    fee = float(execution.get("fee_bps", bt.get("fee_bps", 0.0))) / 10000.0
    slippage = float(execution.get("slippage_bps", 0.0)) / 10000.0
    fee_bps = float(execution.get("fee_bps", 0.0))
    slippage_bps = float(execution.get("slippage_bps", 0.0))
    order_type = str(execution.get("order_type", "market_next_bar"))
    allow_short = bool(execution.get("allow_short", False))
    min_position_change = float(execution.get("min_position_change_fraction", risk.get("min_position_change_fraction", 0.0)))
    min_holding_bars = int(execution.get("min_holding_bars", risk.get("min_holding_bars", 0)))
    entry_cooldown_bars = int(execution.get("entry_cooldown_bars", risk.get("entry_cooldown_bars", 0)))
    max_total_exposure = float(risk.get("max_total_exposure_fraction", 1.0))
    block_cross_gap = bool(risk.get("block_cross_gap_pnl", True))

    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        frame = _load_frame(
            config,
            symbol,
            timeframe,
            context_timeframe,
            start=start,
            end=end,
            limit_rows=limit_rows,
            stride=stride,
        )
        if not frame.empty:
            frames[symbol] = frame.set_index("timestamp", drop=False)

    all_timestamps = sorted({ts for frame in frames.values() for ts in frame.index})
    if not all_timestamps:
        raise ValueError("No usable rows found for research loop.")
    progress_file = Path(progress_path) if progress_path else None
    progress_every = max(1, int(progress_every))

    experiment_id = experiment_id or (
        f"research_loop_{_safe_agent_name(agent_type)}_{timeframe}_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    agent = build_technical_agent(config, agent_type, experiment_id=experiment_id)
    memory_enabled = bool(getattr(agent, "uses_memory", False)) or bool(config.get("memory", {}).get("enabled", False))
    memory_cfg = config.get("memory", {})
    memory_state: dict[str, Any] | None = initial_memory_state(symbols) if memory_enabled else None
    memory_rows: list[dict[str, Any]] = []

    positions = {symbol: 0.0 for symbol in symbols}
    position_age = {symbol: 0 for symbol in symbols}
    entry_cooldowns = {symbol: 0 for symbol in symbols}
    equity = initial_cash
    peak_equity = initial_cash
    decision_rows: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []
    position_rows: list[dict[str, Any]] = []
    decision_counts: Counter[str] = Counter()
    execution_counts: Counter[str] = Counter()
    blocked_count = 0
    trade_count = 0
    turnover_sum = 0.0
    symbol_contrib = defaultdict(float)
    symbol_trade_count = defaultdict(int)
    symbol_decision_count = Counter()
    symbol_block_count = Counter()
    total_cost_paid = 0.0
    started_at = datetime.now(timezone.utc)

    if progress_file:
        _append_jsonl(progress_file, {
            "event": "started",
            "experiment_id": experiment_id,
            "agent_type": agent_type,
            "timeframe": timeframe,
            "context_timeframe": context_timeframe,
            "symbols": symbols,
            "total_timestamps": len(all_timestamps),
            "started_at": started_at.isoformat(),
            "progress_every": progress_every,
            "limit_rows": limit_rows,
            "stride": stride,
        })
    print(
        f"[{datetime.now(timezone.utc).isoformat()}] started {experiment_id} "
        f"timeframe={timeframe} symbols={len(symbols)} timestamps={len(all_timestamps)}",
        flush=True,
    )

    for step_index, timestamp in enumerate(all_timestamps, start=1):
        row_map: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            if timestamp not in frame.index:
                continue
            row = frame.loc[timestamp]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[-1]
            if pd.isna(row.get("future_return_1")):
                continue
            row_map[symbol] = row
        if not row_map:
            continue

        total_exposure_before = float(sum(abs(v) for v in positions.values()))
        state = _build_state(
            row_map,
            positions,
            position_age,
            entry_cooldowns,
            timestamp=pd.Timestamp(timestamp),
            timeframe=timeframe,
            context_timeframe=context_timeframe,
            equity=equity,
            total_exposure=total_exposure_before,
            memory_state=memory_state,
        )
        memory_before = deepcopy(memory_state) if memory_enabled else None
        intents = agent.decide(state)
        intents_by_symbol = {intent.symbol: intent for intent in intents}

        planned: dict[str, dict[str, Any]] = {}
        target_positions = dict(positions)
        for symbol, row in row_map.items():
            intent = intents_by_symbol.get(symbol)
            if intent is None:
                continue
            current_position = float(positions.get(symbol, 0.0))
            current_age = int(position_age.get(symbol, 0))
            cooldown_remaining = int(entry_cooldowns.get(symbol, 0))
            desired = _intent_target(
                intent.side,
                float(intent.target_position_fraction),
                current_position,
                allow_short=allow_short,
            )
            risk_permission = "allow"
            risk_reason = "no_position_change"
            hard_constraints: list[str] = []
            blocked = False
            pre_scale_target = desired

            if _is_entry_or_increase(current_position, desired):
                decision = check_entry(
                    state.symbols[symbol].technical,
                    config,
                    desired,
                    confidence=intent.confidence,
                    current_position_fraction=current_position,
                    cooldown_bars_remaining=cooldown_remaining,
                )
                if decision.allowed:
                    pre_scale_target = float(decision.max_position_fraction)
                    risk_permission = "allow"
                    risk_reason = decision.reason
                    hard_constraints = list(decision.hard_constraints_triggered)
                else:
                    pre_scale_target = current_position
                    risk_permission = "deny"
                    risk_reason = decision.reason
                    hard_constraints = list(decision.hard_constraints_triggered)
                    blocked = True
            elif _is_reduce_or_exit(current_position, desired):
                risk_permission = "reduce"
                risk_reason = "position_reduction"
                pre_scale_target = desired
            else:
                pre_scale_target = current_position

            final_target = float(pre_scale_target)
            if not allow_short:
                final_target = max(0.0, final_target)
            if _is_reduce_or_exit(current_position, final_target) and min_holding_bars > 0 and current_age < min_holding_bars:
                final_target = current_position
                risk_permission = "deny"
                hard_constraints = list(hard_constraints) + ["min_holding_period_active"]
                risk_reason = f"{risk_reason};min_holding_period_active" if risk_reason else "min_holding_period_active"
                blocked = True
            elif min_position_change > 0 and abs(final_target - current_position) > 1e-12 and abs(final_target - current_position) < min_position_change:
                final_target = current_position
                risk_permission = "deny"
                hard_constraints = list(hard_constraints) + ["position_change_below_minimum"]
                risk_reason = f"{risk_reason};position_change_below_minimum" if risk_reason else "position_change_below_minimum"
                blocked = True

            target_positions[symbol] = final_target
            planned[symbol] = {
                "intent": intent,
                "current_position": current_position,
                "current_position_age_bars": current_age,
                "entry_cooldown_bars_remaining": cooldown_remaining,
                "desired_position": desired,
                "target_before_portfolio_cap": float(pre_scale_target),
                "risk_permission": risk_permission,
                "risk_reason": risk_reason,
                "hard_constraints": hard_constraints,
                "blocked": blocked,
                "portfolio_scaled": False,
            }

        target_total_exposure = float(sum(abs(v) for v in target_positions.values()))
        if target_total_exposure > max_total_exposure > 0:
            scale = max_total_exposure / target_total_exposure
            for symbol in target_positions:
                target_positions[symbol] *= scale
            for symbol, plan in planned.items():
                if abs(plan["target_before_portfolio_cap"]) > 0:
                    plan["portfolio_scaled"] = True
                    plan["hard_constraints"] = list(plan["hard_constraints"]) + ["portfolio_exposure_scaled"]
                    if plan["risk_reason"] in {"allowed", "no_position_change"}:
                        plan["risk_reason"] = "portfolio_exposure_scaled"
                    else:
                        plan["risk_reason"] = f"{plan['risk_reason']};portfolio_exposure_scaled"

        turnover = float(sum(abs(target_positions.get(s, 0.0) - positions.get(s, 0.0)) for s in symbols))
        cost_return = turnover * (fee + slippage)
        gross_return = 0.0
        blocked_cross_gap_symbols: list[str] = []
        effective_positions: dict[str, float] = {}
        return_contributions: dict[str, float] = {}
        for symbol, row in row_map.items():
            position = float(target_positions.get(symbol, 0.0))
            if block_cross_gap and bool(row.get("future_is_gap_from_previous_1", False)):
                effective_position = 0.0
                if position > 0:
                    blocked_cross_gap_symbols.append(symbol)
            else:
                effective_position = position
            contribution = effective_position * float(row["future_return_1"])
            effective_positions[symbol] = effective_position
            return_contributions[symbol] = contribution
            gross_return += contribution
            symbol_contrib[symbol] += contribution

        net_return = gross_return - cost_return
        equity *= 1.0 + net_return
        peak_equity = max(peak_equity, equity)
        drawdown = equity / peak_equity - 1.0 if peak_equity else 0.0
        total_cost_paid += equity * cost_return
        turnover_sum += turnover
        if turnover > 1e-12:
            trade_count += 1

        total_exposure_after = float(sum(abs(v) for v in target_positions.values()))
        for symbol, plan in planned.items():
            intent = plan["intent"]
            target = float(target_positions.get(symbol, 0.0))
            current = float(plan["current_position"])
            action_taken = _action_from_positions(current, target)
            if abs(target - current) > 1e-12:
                symbol_trade_count[symbol] += 1
            if plan["blocked"]:
                blocked_count += 1
                symbol_block_count[symbol] += 1
            decision_counts[intent.side] += 1
            symbol_decision_count[symbol] += 1

            execution_side = "hold"
            if target > current + 1e-12:
                execution_side = "buy"
            elif target < current - 1e-12:
                execution_side = "sell"
            execution_status = "blocked" if plan["blocked"] else ("approved" if execution_side != "hold" else "draft")
            execution_counts[execution_status] += 1

            risk_model = RiskGuardDecision(
                timestamp=intent.timestamp,
                symbol=symbol,
                permission=plan["risk_permission"],
                max_position_fraction=abs(target),
                reason=plan["risk_reason"],
                hard_constraints_triggered=list(plan["hard_constraints"]),
            )
            draft = ExecutionDraft(
                timestamp=intent.timestamp,
                symbol=symbol,
                side=execution_side,
                order_type=order_type,
                target_position_fraction=target,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                status=execution_status,
            )
            row = row_map[symbol]
            decision_rows.append({
                "timestamp": pd.Timestamp(timestamp).isoformat(),
                "experiment_id": experiment_id,
                "symbol": symbol,
                "agent_type": agent_type,
                "source_agent": intent.source_agent,
                "side": intent.side,
                "intent_target_position_fraction": float(intent.target_position_fraction),
                "current_position_fraction": current,
                "current_position_age_bars": int(plan["current_position_age_bars"]),
                "entry_cooldown_bars_remaining": int(plan["entry_cooldown_bars_remaining"]),
                "desired_position_fraction": float(plan["desired_position"]),
                "target_before_portfolio_cap": float(plan["target_before_portfolio_cap"]),
                "approved_position_fraction": target,
                "confidence": intent.confidence,
                "technical_score": intent.metadata.get("technical_score"),
                "thesis": intent.thesis,
                "intent_metadata": json.dumps(_jsonable(intent.metadata), ensure_ascii=False),
                "risk_flags": ",".join(intent.risk_flags),
                "evidence": "; ".join(intent.evidence),
                "risk_permission": risk_model.permission,
                "risk_reason": risk_model.reason,
                "hard_constraints_triggered": ",".join(risk_model.hard_constraints_triggered),
                "portfolio_scaled": bool(plan["portfolio_scaled"]),
                "execution_side": draft.side,
                "execution_status": draft.status,
                "action_taken": action_taken,
                "future_return_1": float(row["future_return_1"]),
                "effective_position_fraction": float(effective_positions.get(symbol, target)),
                "cross_gap_pnl_blocked": bool(symbol in blocked_cross_gap_symbols),
                "position_return_contribution": float(return_contributions.get(symbol, target * float(row["future_return_1"]))),
                "close": float(row["close"]) if not pd.isna(row.get("close")) else None,
                "equity_after_step": float(equity),
                "drawdown_after_step": float(drawdown),
            })
            position_rows.append({
                "timestamp": pd.Timestamp(timestamp).isoformat(),
                "experiment_id": experiment_id,
                "symbol": symbol,
                "position_fraction": target,
                "close": float(row["close"]) if not pd.isna(row.get("close")) else None,
                "equity": float(equity),
                "total_exposure_fraction": total_exposure_after,
            })

        equity_rows.append({
            "timestamp": pd.Timestamp(timestamp).isoformat(),
            "experiment_id": experiment_id,
            "equity": float(equity),
            "net_return": float(net_return),
            "gross_return": float(gross_return),
            "cost_return": float(cost_return),
            "turnover": float(turnover),
            "total_exposure_fraction": total_exposure_after,
            "drawdown": float(drawdown),
            "active_symbol_count": int(len(row_map)),
            "blocked_cross_gap_symbols": ",".join(blocked_cross_gap_symbols),
        })
        if memory_enabled:
            memory_decisions = []
            for symbol, plan in planned.items():
                intent = plan["intent"]
                target = float(target_positions.get(symbol, 0.0))
                current = float(plan["current_position"])
                memory_decisions.append({
                    "symbol": symbol,
                    "side": intent.side,
                    "action_taken": _action_from_positions(current, target),
                    "approved_position_fraction": target,
                    "confidence": intent.confidence,
                    "thesis": intent.thesis,
                })
            model_memory_update = getattr(agent, "last_memory_update", {})
            memory_after = merge_memory_state(
                memory_before,
                model_memory_update,
                symbols=symbols,
                timestamp=pd.Timestamp(timestamp).isoformat(),
                decisions=memory_decisions,
                positions_before=positions,
                positions_after=target_positions,
                position_age_before=position_age,
                equity_after=equity,
                net_return=net_return,
                total_exposure_after=total_exposure_after,
                return_contributions=return_contributions,
                max_recent=int(memory_cfg.get("max_recent_decisions", 5)),
                text_limit=int(memory_cfg.get("text_limit", 360)),
            )
            memory_rows.append({
                "timestamp": pd.Timestamp(timestamp).isoformat(),
                "experiment_id": experiment_id,
                "agent_type": agent_type,
                "memory_version": "layered_memory_v1",
                "memory_before": json.dumps(_jsonable(memory_before), ensure_ascii=False),
                "model_memory_update": json.dumps(_jsonable(model_memory_update), ensure_ascii=False),
                "memory_after": json.dumps(_jsonable(memory_after), ensure_ascii=False),
            })
            memory_state = memory_after
        next_position_age: dict[str, int] = {}
        next_entry_cooldowns: dict[str, int] = {}
        for symbol in symbols:
            old_position = float(positions.get(symbol, 0.0))
            new_position = float(target_positions.get(symbol, 0.0))
            if symbol not in row_map:
                next_position_age[symbol] = int(position_age.get(symbol, 0))
                next_entry_cooldowns[symbol] = int(entry_cooldowns.get(symbol, 0))
                continue
            if abs(new_position) > 1e-12:
                next_position_age[symbol] = int(position_age.get(symbol, 0)) + 1 if abs(old_position) > 1e-12 else 1
                next_entry_cooldowns[symbol] = 0
            else:
                next_position_age[symbol] = 0
                if abs(old_position) > 1e-12 and abs(new_position) <= 1e-12:
                    next_entry_cooldowns[symbol] = max(0, entry_cooldown_bars)
                else:
                    next_entry_cooldowns[symbol] = max(0, int(entry_cooldowns.get(symbol, 0)) - 1)
        positions = target_positions
        position_age = next_position_age
        entry_cooldowns = next_entry_cooldowns

        if progress_file and (step_index == 1 or step_index % progress_every == 0 or step_index == len(all_timestamps)):
            elapsed_seconds = max(0.001, (datetime.now(timezone.utc) - started_at).total_seconds())
            timestamps_per_hour = step_index / elapsed_seconds * 3600.0
            remaining = len(all_timestamps) - step_index
            eta_seconds = remaining / max(timestamps_per_hour / 3600.0, 1e-12)
            row = {
                "event": "progress",
                "experiment_id": experiment_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "data_timestamp": pd.Timestamp(timestamp).isoformat(),
                "step": step_index,
                "total_steps": len(all_timestamps),
                "percent_complete": step_index / len(all_timestamps),
                "elapsed_seconds": elapsed_seconds,
                "eta_seconds": eta_seconds,
                "timestamps_per_hour": timestamps_per_hour,
                "equity": equity,
                "total_return": equity / initial_cash - 1.0,
                "drawdown": drawdown,
                "trade_count": trade_count,
                "blocked_count": blocked_count,
                "turnover_sum": turnover_sum,
                "total_cost_paid_approx": total_cost_paid,
                "active_symbol_count": len(row_map),
                "total_exposure_fraction": total_exposure_after,
                "agent_usage": _agent_usage(agent),
            }
            _append_jsonl(progress_file, row)
            print(
                f"[{row['timestamp']}] {experiment_id} "
                f"{step_index}/{len(all_timestamps)} "
                f"pct={row['percent_complete']:.2%} "
                f"return={row['total_return']:.4%} "
                f"trades={trade_count} blocked={blocked_count} "
                f"live_calls={row['agent_usage']['live_call_count']} "
                f"cache_hits={row['agent_usage']['cache_hit_count']} "
                f"eta_hours={eta_seconds / 3600.0:.2f}",
                flush=True,
            )

    decisions = pd.DataFrame(decision_rows)
    equity_curve = pd.DataFrame(equity_rows)
    position_history = pd.DataFrame(position_rows)
    memory_history = pd.DataFrame(memory_rows)
    summary = _summarize(
        decisions,
        equity_curve,
        position_history,
        experiment_id=experiment_id,
        agent_type=agent_type,
        symbols=symbols,
        timeframe=timeframe,
        context_timeframe=context_timeframe,
        initial_cash=initial_cash,
        trade_count=trade_count,
        blocked_count=blocked_count,
        turnover_sum=turnover_sum,
        total_cost_paid=total_cost_paid,
        decision_counts=decision_counts,
        execution_counts=execution_counts,
        symbol_contrib=symbol_contrib,
        symbol_trade_count=symbol_trade_count,
        symbol_decision_count=symbol_decision_count,
        symbol_block_count=symbol_block_count,
        start=start,
        end=end,
        limit_rows=limit_rows,
        stride=stride,
        min_position_change=min_position_change,
        min_holding_bars=min_holding_bars,
        entry_cooldown_bars=entry_cooldown_bars,
        min_confidence_for_entry=float(risk.get("min_confidence_for_entry", 0.0)),
    )
    summary["memory"] = {
        "enabled": bool(memory_enabled),
        "schema_version": "layered_memory_v1" if memory_enabled else None,
        "rows": int(len(memory_rows)),
        "max_recent_decisions": int(memory_cfg.get("max_recent_decisions", 5)) if memory_enabled else 0,
        "text_limit": int(memory_cfg.get("text_limit", 360)) if memory_enabled else 0,
    }

    audit_dir = resolve_project_path(config["outputs"].get("audit_dir", "data/audit"))
    report_dir = resolve_project_path(config["outputs"].get("backtest_report_dir", "reports/backtest"))
    experiment_dir = resolve_project_path(config["outputs"].get("experiment_dir", "reports/experiments"))
    audit_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir.mkdir(parents=True, exist_ok=True)

    base = _safe_agent_name(experiment_id)
    decisions_path = audit_dir / f"{base}_decisions.parquet"
    equity_path = audit_dir / f"{base}_equity.parquet"
    positions_path = audit_dir / f"{base}_positions.parquet"
    memory_path = audit_dir / f"{base}_memory.parquet"
    summary_path = report_dir / f"{base}_summary.json"
    manifest_path = experiment_dir / f"{base}.json"
    latest_manifest_path = experiment_dir / "research_loop_latest.json"

    decisions.to_parquet(decisions_path, index=False)
    equity_curve.to_parquet(equity_path, index=False)
    position_history.to_parquet(positions_path, index=False)
    if memory_enabled:
        memory_history.to_parquet(memory_path, index=False)
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    manifest = {
        "experiment_id": experiment_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "agent_type": agent_type,
        "paths": {
            "decisions": str(decisions_path),
            "equity": str(equity_path),
            "positions": str(positions_path),
            "memory": str(memory_path) if memory_enabled else None,
            "summary": str(summary_path),
        },
        "summary": summary,
    }
    manifest_path.write_text(json.dumps(_jsonable(manifest), indent=2), encoding="utf-8")
    latest_manifest_path.write_text(json.dumps(_jsonable(manifest), indent=2), encoding="utf-8")
    if progress_file:
        _append_jsonl(progress_file, {
            "event": "completed",
            "experiment_id": experiment_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "paths": manifest["paths"],
            "summary": summary,
            "agent_usage": _agent_usage(agent),
        })
    print(
        f"[{datetime.now(timezone.utc).isoformat()}] completed {experiment_id} "
        f"summary={summary_path}",
        flush=True,
    )

    return {
        "decisions": decisions_path,
        "equity": equity_path,
        "positions": positions_path,
        "memory": memory_path if memory_enabled else None,
        "summary": summary_path,
        "manifest": manifest_path,
        "latest_manifest": latest_manifest_path,
    }


def _summarize(
    decisions: pd.DataFrame,
    equity_curve: pd.DataFrame,
    position_history: pd.DataFrame,
    *,
    experiment_id: str,
    agent_type: str,
    symbols: list[str],
    timeframe: str,
    context_timeframe: str,
    initial_cash: float,
    trade_count: int,
    blocked_count: int,
    turnover_sum: float,
    total_cost_paid: float,
    decision_counts: Counter[str],
    execution_counts: Counter[str],
    symbol_contrib: defaultdict[str, float],
    symbol_trade_count: defaultdict[str, int],
    symbol_decision_count: Counter[str],
    symbol_block_count: Counter[str],
    start: str | None,
    end: str | None,
    limit_rows: int,
    stride: int,
    min_position_change: float,
    min_holding_bars: int,
    entry_cooldown_bars: int,
    min_confidence_for_entry: float,
) -> dict[str, Any]:
    if equity_curve.empty:
        return {
            "experiment_id": experiment_id,
            "agent_type": agent_type,
            "rows": 0,
            "note": "No equity rows generated.",
        }

    final_equity = float(equity_curve["equity"].iloc[-1])
    total_return = final_equity / initial_cash - 1.0
    max_drawdown = float(equity_curve["drawdown"].min())
    returns = equity_curve["net_return"].astype(float)
    periods = _periods_per_year(timeframe)
    return_std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    sharpe_approx = None
    if periods and return_std > 0:
        sharpe_approx = float((returns.mean() / return_std) * math.sqrt(periods))
    annualized_return_approx = None
    if periods and len(equity_curve) > 0 and final_equity > 0:
        annualized_return_approx = float((final_equity / initial_cash) ** (periods / len(equity_curve)) - 1.0)

    by_symbol = []
    for symbol in symbols:
        sdf = decisions[decisions["symbol"] == symbol] if not decisions.empty else pd.DataFrame()
        pdf = position_history[position_history["symbol"] == symbol] if not position_history.empty else pd.DataFrame()
        by_symbol.append({
            "symbol": symbol,
            "decision_count": int(symbol_decision_count.get(symbol, 0)),
            "trade_count": int(symbol_trade_count.get(symbol, 0)),
            "blocked_count": int(symbol_block_count.get(symbol, 0)),
            "gross_contribution_sum": float(symbol_contrib.get(symbol, 0.0)),
            "mean_position_fraction": float(pdf["position_fraction"].mean()) if not pdf.empty else 0.0,
            "buy_count": int((sdf["side"] == "buy").sum()) if not sdf.empty else 0,
            "reduce_count": int((sdf["side"] == "reduce").sum()) if not sdf.empty else 0,
            "hold_count": int((sdf["side"] == "hold").sum()) if not sdf.empty else 0,
        })

    exposure = equity_curve["total_exposure_fraction"].astype(float)
    return {
        "experiment_id": experiment_id,
        "agent_type": agent_type,
        "timeframe": timeframe,
        "context_timeframe": context_timeframe,
        "symbols": symbols,
        "start_arg": start,
        "end_arg": end,
        "limit_rows_per_symbol": int(limit_rows),
        "stride": int(stride),
        "first_timestamp": equity_curve["timestamp"].iloc[0],
        "last_timestamp": equity_curve["timestamp"].iloc[-1],
        "equity_rows": int(len(equity_curve)),
        "decision_rows": int(len(decisions)),
        "initial_cash": float(initial_cash),
        "final_equity": final_equity,
        "total_return": float(total_return),
        "annualized_return_approx": annualized_return_approx,
        "max_drawdown": max_drawdown,
        "mean_bar_return": float(returns.mean()),
        "return_std": return_std,
        "sharpe_approx": sharpe_approx,
        "trade_timestamps": int(trade_count),
        "blocked_decisions": int(blocked_count),
        "turnover_sum": float(turnover_sum),
        "total_cost_paid_approx": float(total_cost_paid),
        "average_exposure_fraction": float(exposure.mean()) if len(exposure) else 0.0,
        "max_exposure_fraction": float(exposure.max()) if len(exposure) else 0.0,
        "decision_counts": dict(decision_counts),
        "execution_status_counts": dict(execution_counts),
        "source_agent_counts": decisions["source_agent"].value_counts(dropna=False).to_dict() if not decisions.empty else {},
        "trade_controls": {
            "min_position_change_fraction": float(min_position_change),
            "min_holding_bars": int(min_holding_bars),
            "entry_cooldown_bars": int(entry_cooldown_bars),
            "min_confidence_for_entry": float(min_confidence_for_entry),
        },
        "by_symbol": by_symbol,
        "method_notes": [
            "No-news research loop: market/features -> agent -> risk guard -> execution draft -> portfolio PnL -> audit.",
            "Future labels are used only after agent decisions for evaluation.",
            "Position fractions are portfolio equity fractions; costs use turnover * (fee_bps + slippage_bps).",
            "hold keeps the current position; flat exits to zero; buy may only increase/maintain long exposure; reduce may only lower exposure.",
            "This is a research backtest, not a live execution engine.",
        ],
    }
