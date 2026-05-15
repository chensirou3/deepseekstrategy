from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.features.technical import feature_path
from agent_trading_lab.risk.guard import block_cross_gap_pnl, check_entry


def _baseline_signal(df: pd.DataFrame) -> pd.Series:
    return (
        (df["ema_fast"] > df["ema_slow"])
        & (df["macd_hist"] > 0)
        & (df["rsi"].between(50, 75))
        & (df["trend_state"].isin(["bullish", "mixed"]))
    )


def run_gap_aware_backtest(config: dict) -> tuple[Path, Path, Path]:
    bt = config["backtest"]
    timeframe = bt["timeframe"]
    execution = config.get("execution", {})
    risk = config.get("risk", {})
    fee = float(execution.get("fee_bps", bt.get("fee_bps", 1.0))) / 10000.0
    slippage = float(execution.get("slippage_bps", 0.0)) / 10000.0
    max_position = float(risk.get("max_position_fraction", 0.2))

    summaries = []
    audits = []
    equity_rows = []

    for symbol in bt["symbols"]:
        df = pd.read_parquet(feature_path(config, symbol, timeframe)).sort_values("timestamp").copy()
        df = df.dropna(subset=["return_1", "ema_fast", "ema_slow", "macd_hist", "rsi", "atr_pct"])
        signal = _baseline_signal(df)

        position = 0.0
        equity = 1.0
        peak = 1.0
        max_drawdown = 0.0
        trade_count = 0
        blocked_count = 0
        exposure_sum = 0.0

        for idx, row in df.iterrows():
            desired = max_position if bool(signal.loc[idx]) else 0.0
            cross_gap_blocked = block_cross_gap_pnl(row, config)
            effective_position = 0.0 if cross_gap_blocked else position
            gross_return = effective_position * float(row["return_1"])

            decision = check_entry(row, config, desired) if desired > 0 else check_entry(row, config, 0.0)
            target_position = decision.max_position_fraction if desired > 0 and decision.allowed else 0.0
            if desired > 0 and not decision.allowed:
                blocked_count += 1
            turnover = abs(target_position - position)
            cost = turnover * (fee + slippage)
            net_return = gross_return - cost
            equity *= (1 + net_return)
            peak = max(peak, equity)
            max_drawdown = min(max_drawdown, equity / peak - 1)
            if turnover > 0:
                trade_count += 1

            action = "hold"
            if target_position > position:
                action = "enter_long"
            elif target_position < position:
                action = "exit_or_reduce"

            audits.append({
                "timestamp": row["timestamp"],
                "symbol": symbol,
                "agent_name": "gap_aware_baseline_rule",
                "input_snapshot_id": f"{symbol}:{timeframe}:{row['timestamp']}",
                "input_summary": "ema/macd/rsi/trend_state; gap-aware deterministic risk guard; one-bar research execution",
                "output_decision": "long" if desired > 0 else "flat",
                "confidence": None,
                "action_taken": action,
                "target_position_fraction": target_position,
                "blocked_by_risk": bool(desired > 0 and not decision.allowed),
                "risk_reason": decision.reason,
                "cross_gap_pnl_blocked": bool(cross_gap_blocked),
                "realized_outcome": net_return,
                "equity": equity,
            })
            equity_rows.append({
                "timestamp": row["timestamp"],
                "symbol": symbol,
                "equity": equity,
                "position_fraction": target_position,
                "net_return": net_return,
                "drawdown": equity / peak - 1,
            })
            exposure_sum += target_position
            position = target_position

        summaries.append({
            "symbol": symbol,
            "timeframe": timeframe,
            "rows_used": int(len(df)),
            "start": pd.Timestamp(df["timestamp"].iloc[0]).isoformat() if len(df) else None,
            "end": pd.Timestamp(df["timestamp"].iloc[-1]).isoformat() if len(df) else None,
            "total_return": float(equity - 1),
            "max_drawdown": float(max_drawdown),
            "exposure_fraction": float(exposure_sum / len(df)) if len(df) else 0.0,
            "trade_count": int(trade_count),
            "blocked_entry_count": int(blocked_count),
            "note": "Gap-aware plumbing baseline. Not a recommended trading strategy.",
        })

    audit_dir = resolve_project_path(config["outputs"]["audit_dir"])
    report_dir = resolve_project_path(config["outputs"]["backtest_report_dir"])
    audit_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    decisions_path = audit_dir / "gap_aware_decisions.parquet"
    equity_path = audit_dir / "gap_aware_equity.parquet"
    summary_path = report_dir / "gap_aware_summary.json"
    pd.DataFrame(audits).to_parquet(decisions_path, index=False)
    pd.DataFrame(equity_rows).to_parquet(equity_path, index=False)
    summary_path.write_text(json.dumps({"summaries": summaries}, indent=2), encoding="utf-8")
    return decisions_path, equity_path, summary_path
