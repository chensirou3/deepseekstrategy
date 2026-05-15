from __future__ import annotations

import argparse
from pathlib import Path

from agent_trading_lab.backtest.research_loop import run_research_loop
from agent_trading_lab.common.config import load_config


def _symbols(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [x.strip().upper() for x in value.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the no-news agent research loop backtest.")
    parser.add_argument("--config", default="configs/full_market_no_news.toml")
    parser.add_argument(
        "--agent",
        default="rule",
        choices=["rule", "deepseek", "deepseek_batch", "deepseek_batch_memory", "deepseek_dry_run"],
    )
    parser.add_argument("--symbols", default=None, help="Comma-separated symbols. Defaults to config backtest symbols.")
    parser.add_argument("--timeframe", default=None)
    parser.add_argument("--context-timeframe", default=None)
    parser.add_argument("--start", default=None, help="Inclusive UTC start timestamp/date.")
    parser.add_argument("--end", default=None, help="Inclusive UTC end timestamp/date.")
    parser.add_argument("--limit-rows", type=int, default=0, help="Tail rows per symbol after filtering. 0 means all rows.")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--max-live-calls-per-run", type=int, default=None)
    parser.add_argument("--min-confidence-for-entry", type=float, default=None)
    parser.add_argument("--progress-path", default=None)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    if args.max_live_calls_per_run is not None:
        config.setdefault("model", {}).setdefault("deepseek", {})["max_live_calls_per_run"] = int(args.max_live_calls_per_run)
    if args.min_confidence_for_entry is not None:
        config.setdefault("risk", {})["min_confidence_for_entry"] = float(args.min_confidence_for_entry)
    paths = run_research_loop(
        config,
        agent_type=args.agent,
        symbols=_symbols(args.symbols),
        timeframe=args.timeframe,
        context_timeframe=args.context_timeframe,
        start=args.start,
        end=args.end,
        limit_rows=args.limit_rows,
        stride=args.stride,
        experiment_id=args.experiment_id,
        progress_path=args.progress_path,
        progress_every=args.progress_every,
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
