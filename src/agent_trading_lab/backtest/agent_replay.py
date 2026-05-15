from __future__ import annotations

from pathlib import Path
import json
from typing import Any

import pandas as pd

from agent_trading_lab.agents.factory import build_technical_agent
from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.schemas import AgentState, ExecutionDraft, RiskGuardDecision
from agent_trading_lab.features.alignment import aligned_feature_path
from agent_trading_lab.features.technical import feature_path
from agent_trading_lab.labels.future_returns import label_path
from agent_trading_lab.risk.guard import check_entry

MARKET_COLUMNS = {"open", "high", "low", "close", "volume"}
IDENTITY_COLUMNS = {"timestamp", "symbol", "timeframe"}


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


def _load_frame(config: dict, symbol: str, timeframe: str, context_timeframe: str) -> pd.DataFrame:
    aligned_path = aligned_feature_path(config, symbol, timeframe, context_timeframe)
    if aligned_path.exists():
        df = pd.read_parquet(aligned_path)
    else:
        df = pd.read_parquet(feature_path(config, symbol, timeframe))
    labels = label_path(config, symbol, timeframe)
    if labels.exists():
        label_df = pd.read_parquet(labels)
        keep = [c for c in label_df.columns if c == "timestamp" or c.startswith("future_") or c.startswith("mfe_") or c.startswith("mae_")]
        df = df.merge(label_df[keep], on="timestamp", how="left")
    return df.sort_values("timestamp").reset_index(drop=True)


def _row_to_state(symbol: str, row: pd.Series, timeframe: str, context_timeframe: str, include_events: bool = False) -> AgentState:
    prefix = f"context_{context_timeframe}_"
    technical = {}
    context = {}
    for col, value in row.items():
        if col in IDENTITY_COLUMNS or col in MARKET_COLUMNS:
            continue
        if col.startswith("future_") or col.startswith("mfe_") or col.startswith("mae_"):
            continue
        if col == "context_timestamp":
            continue
        if col.startswith(prefix):
            context[col.removeprefix(prefix)] = _clean(value)
        elif not col.startswith("context_"):
            technical[col] = _clean(value)
    timestamp = pd.Timestamp(row["timestamp"]).isoformat()
    payload = {
        "schema_version": "0.1",
        "mode": "historical_replay_no_news" if not include_events else "historical_replay",
        "primary_timeframe": timeframe,
        "context_timeframe": context_timeframe,
        "generated_at_data_time": timestamp,
        "symbols": {
            symbol: {
                "timestamp": timestamp,
                "market": {c: _clean(row[c]) for c in MARKET_COLUMNS if c in row.index},
                "technical": technical,
                "context_technical": context or None,
                "events": None,
                "portfolio_stub": {"position_size": 0, "cash_available": None, "risk_budget": None},
            }
        },
        "notes": ["historical replay state", "labels are not included in agent input"],
    }
    return AgentState.model_validate(payload)


def run_agent_replay(
    config: dict,
    *,
    agent_type: str = "rule",
    symbols: list[str] | None = None,
    timeframe: str | None = None,
    context_timeframe: str | None = None,
    limit_rows: int = 50,
    stride: int = 1,
) -> tuple[Path, Path]:
    bt = config["backtest"]
    timeframe = timeframe or bt.get("timeframe", "1h")
    context_timeframe = context_timeframe or config.get("state", {}).get("context_timeframe", "4h")
    symbols = symbols or list(bt["symbols"])
    agent = build_technical_agent(config, agent_type)
    execution = config.get("execution", {})
    fee = float(execution.get("fee_bps", bt.get("fee_bps", 0.0))) / 10000.0
    slippage = float(execution.get("slippage_bps", 0.0)) / 10000.0
    order_type = str(execution.get("order_type", "market_next_bar"))

    rows: list[dict[str, Any]] = []
    for symbol in symbols:
        df = _load_frame(config, symbol, timeframe, context_timeframe)
        df = df.dropna(subset=["ema_fast", "ema_slow", "macd_hist", "rsi", "atr_pct"])
        if stride > 1:
            df = df.iloc[::stride]
        if limit_rows > 0:
            df = df.tail(limit_rows)
        for _, row in df.iterrows():
            state = _row_to_state(symbol, row, timeframe, context_timeframe, include_events=False)
            intents = agent.decide(state)
            intent = intents[0]
            desired = intent.target_position_fraction if intent.side == "buy" else 0.0
            risk_decision = check_entry(state.symbols[symbol].technical, config, desired)
            approved_position = risk_decision.max_position_fraction if risk_decision.allowed and intent.side == "buy" else 0.0
            draft = ExecutionDraft(
                timestamp=intent.timestamp,
                symbol=symbol,
                side="buy" if approved_position > 0 else "hold",
                order_type=order_type,
                target_position_fraction=approved_position,
                fee_bps=float(execution.get("fee_bps", 0.0)),
                slippage_bps=float(execution.get("slippage_bps", 0.0)),
                status="approved" if approved_position > 0 else ("blocked" if intent.side == "buy" else "draft"),
            )
            risk_model = RiskGuardDecision(
                timestamp=intent.timestamp,
                symbol=symbol,
                permission="allow" if risk_decision.allowed else "deny",
                max_position_fraction=risk_decision.max_position_fraction,
                reason=risk_decision.reason,
                hard_constraints_triggered=list(risk_decision.hard_constraints_triggered),
            )
            future_return_1 = _clean(row.get("future_return_1"))
            estimated_step_return = None
            if future_return_1 is not None and approved_position > 0:
                estimated_step_return = approved_position * float(future_return_1) - approved_position * (fee + slippage)
            rows.append({
                "timestamp": intent.timestamp.isoformat(),
                "symbol": symbol,
                "agent_type": agent_type,
                "source_agent": intent.source_agent,
                "side": intent.side,
                "target_position_fraction": intent.target_position_fraction,
                "confidence": intent.confidence,
                "technical_score": intent.metadata.get("technical_score"),
                "thesis": intent.thesis,
                "risk_flags": ",".join(intent.risk_flags),
                "evidence": "; ".join(intent.evidence),
                "risk_permission": risk_model.permission,
                "risk_reason": risk_model.reason,
                "approved_position_fraction": approved_position,
                "execution_side": draft.side,
                "execution_status": draft.status,
                "future_return_1": future_return_1,
                "estimated_step_return": estimated_step_return,
            })

    result = pd.DataFrame(rows)
    audit_dir = resolve_project_path(config["outputs"].get("audit_dir", "data/audit"))
    report_dir = resolve_project_path(config["outputs"].get("backtest_report_dir", "reports/backtest"))
    audit_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    safe_agent = agent_type.replace("/", "_")
    parquet_path = audit_dir / f"agent_replay_{safe_agent}_latest.parquet"
    summary_path = report_dir / f"agent_replay_{safe_agent}_summary.json"
    result.to_parquet(parquet_path, index=False)
    summary = _summarize(result, agent_type=agent_type, symbols=symbols, timeframe=timeframe, context_timeframe=context_timeframe)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return parquet_path, summary_path


def _summarize(result: pd.DataFrame, *, agent_type: str, symbols: list[str], timeframe: str, context_timeframe: str) -> dict[str, Any]:
    if result.empty:
        return {"agent_type": agent_type, "symbols": symbols, "rows": 0}
    grouped = []
    for symbol, df in result.groupby("symbol"):
        approved = df[df["approved_position_fraction"] > 0]
        grouped.append({
            "symbol": symbol,
            "rows": int(len(df)),
            "buy_count": int((df["side"] == "buy").sum()),
            "approved_count": int((df["approved_position_fraction"] > 0).sum()),
            "blocked_count": int(((df["side"] == "buy") & (df["approved_position_fraction"] <= 0)).sum()),
            "mean_confidence": float(df["confidence"].dropna().mean()) if df["confidence"].notna().any() else None,
            "estimated_signal_return_sum": float(approved["estimated_step_return"].dropna().sum()) if not approved.empty else 0.0,
        })
    return {
        "agent_type": agent_type,
        "timeframe": timeframe,
        "context_timeframe": context_timeframe,
        "symbols": symbols,
        "rows": int(len(result)),
        "side_counts": result["side"].value_counts(dropna=False).to_dict(),
        "execution_status_counts": result["execution_status"].value_counts(dropna=False).to_dict(),
        "by_symbol": grouped,
        "note": "Signal replay only. Labels are used only after decisions for evaluation, not as agent inputs.",
    }
