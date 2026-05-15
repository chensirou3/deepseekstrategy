from __future__ import annotations

import argparse
from pathlib import Path

from agent_trading_lab.backtest.agent_replay import run_agent_replay
from agent_trading_lab.common.config import load_config


def _symbols(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [x.strip().upper() for x in value.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a technical agent over historical feature rows.")
    parser.add_argument("--config", default="configs/full_market_no_news.toml")
    parser.add_argument("--agent", default="rule", choices=["rule", "deepseek", "deepseek_dry_run"])
    parser.add_argument("--symbols", default=None, help="Comma-separated symbols. Defaults to config backtest symbols.")
    parser.add_argument("--timeframe", default=None)
    parser.add_argument("--context-timeframe", default=None)
    parser.add_argument("--limit-rows", type=int, default=50)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    parquet, summary = run_agent_replay(
        config,
        agent_type=args.agent,
        symbols=_symbols(args.symbols),
        timeframe=args.timeframe,
        context_timeframe=args.context_timeframe,
        limit_rows=args.limit_rows,
        stride=args.stride,
    )
    print(f"parquet: {parquet}")
    print(f"summary: {summary}")


if __name__ == "__main__":
    main()
