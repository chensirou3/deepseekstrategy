from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.features.technical import feature_path


def run_baseline_backtest(config: dict) -> tuple[Path, Path]:
    bt = config["backtest"]
    timeframe = bt["timeframe"]
    fee = float(bt["fee_bps"]) / 10000.0
    summaries = []
    decisions = []
    for symbol in bt["symbols"]:
        df = pd.read_parquet(feature_path(config, symbol, timeframe)).sort_values("timestamp").copy()
        df = df.dropna(subset=["return_1", "ema_fast", "ema_slow", "macd_hist", "rsi"])
        long_signal = (df["ema_fast"] > df["ema_slow"]) & (df["macd_hist"] > 0) & (df["rsi"].between(50, 75))
        target_position = long_signal.astype(int)
        position = target_position.shift(1).fillna(0)
        turnover = position.diff().abs().fillna(position.abs())
        strategy_return = position * df["return_1"] - turnover * fee
        equity = (1 + strategy_return).cumprod()
        max_equity = equity.cummax()
        drawdown = equity / max_equity - 1
        action = target_position.diff().fillna(target_position).map({1: "enter_long", -1: "exit_long", 0: "hold"}).fillna("hold")
        audit = pd.DataFrame({
            "timestamp": df["timestamp"],
            "symbol": symbol,
            "agent_name": "baseline_plumbing_rule",
            "input_summary": "ema/macd/rsi feature rule; one-bar execution delay",
            "output_decision": target_position.map({1: "long", 0: "flat"}),
            "confidence": None,
            "action_taken": action,
            "blocked_by_risk": False,
            "risk_reason": None,
            "realized_outcome": strategy_return,
        })
        decisions.append(audit)
        summaries.append({
            "symbol": symbol,
            "timeframe": timeframe,
            "rows_used": int(len(df)),
            "start": pd.Timestamp(df["timestamp"].iloc[0]).isoformat() if len(df) else None,
            "end": pd.Timestamp(df["timestamp"].iloc[-1]).isoformat() if len(df) else None,
            "total_return": float(equity.iloc[-1] - 1) if len(equity) else 0.0,
            "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
            "exposure_fraction": float(position.mean()) if len(position) else 0.0,
            "trade_count": int((turnover > 0).sum()),
            "note": "Plumbing-only baseline. Not a recommended trading strategy.",
        })
    audit_dir = resolve_project_path(config["outputs"]["audit_dir"])
    audit_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = audit_dir / "baseline_decisions.parquet"
    pd.concat(decisions, ignore_index=True).to_parquet(decisions_path, index=False)
    report_dir = resolve_project_path(config["outputs"]["backtest_report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = report_dir / "baseline_summary.json"
    summary_path.write_text(json.dumps({"summaries": summaries}, indent=2), encoding="utf-8")
    return decisions_path, summary_path
