from __future__ import annotations

from pathlib import Path
import json
from datetime import datetime, timezone

import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.market_schema import normalize_symbol


def write_portfolio_and_execution_setup(config: dict) -> dict[str, Path]:
    portfolio_dir = resolve_project_path(config["outputs"].get("portfolio_dir", "data/portfolio"))
    execution_dir = resolve_project_path(config["outputs"].get("execution_dir", "data/execution"))
    portfolio_dir.mkdir(parents=True, exist_ok=True)
    execution_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc).isoformat()
    execution = config.get("execution", {})
    symbols = [normalize_symbol(s) for s in config["source"]["market_csv"]["symbols"]]
    initial_cash = float(execution.get("initial_cash", 10000.0))

    portfolio_snapshot = pd.DataFrame([{
        "timestamp": now,
        "cash": initial_cash,
        "total_equity": initial_cash,
        "currency": "USD",
        "position_symbol": None,
        "position_size": 0.0,
        "avg_entry_price": None,
        "unrealized_pnl": 0.0,
        "realized_pnl": 0.0,
        "leverage": 1.0,
        "margin_used": 0.0,
        "mode": execution.get("mode", "research_backtest"),
    }])
    portfolio_path = portfolio_dir / "initial_portfolio_snapshot.parquet"
    portfolio_snapshot.to_parquet(portfolio_path, index=False)

    constraints = {
        "generated_at": now,
        "mode": execution.get("mode", "research_backtest"),
        "symbols": symbols,
        "order_type": execution.get("order_type", "market_next_bar"),
        "allow_short": bool(execution.get("allow_short", False)),
        "fee_bps": float(execution.get("fee_bps", 1.0)),
        "slippage_bps": float(execution.get("slippage_bps", 1.0)),
        "min_order_notional": float(execution.get("min_order_notional", 10.0)),
        "note": "Research execution constraints. No live broker/exchange connection is configured.",
    }
    constraints_path = execution_dir / "execution_constraints.json"
    constraints_path.write_text(json.dumps(constraints, indent=2), encoding="utf-8")
    return {"portfolio_snapshot": portfolio_path, "execution_constraints": constraints_path}
