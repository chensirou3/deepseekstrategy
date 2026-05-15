from __future__ import annotations

import argparse
from pathlib import Path

from agent_trading_lab.common.config import load_config
from agent_trading_lab.data.catalog import write_market_catalog
from agent_trading_lab.data.clean_market import clean_market_bars
from agent_trading_lab.data.validate_market import validate_processed_market
from agent_trading_lab.features.technical import generate_technical_features
from agent_trading_lab.features.alignment import build_aligned_features
from agent_trading_lab.events.processor import process_event_layer
from agent_trading_lab.state.snapshot import build_latest_state
from agent_trading_lab.backtest.baseline import run_baseline_backtest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full phase-1 data, feature, event, and audit preparation.")
    parser.add_argument("--config", default="configs/full_market_all_timeframes.toml")
    args = parser.parse_args()
    config = load_config(Path(args.config))

    print("[1/8] building read-only source catalog")
    print(f"  wrote {write_market_catalog(config)}")

    print("[2/8] cleaning source bars into project-owned parquet")
    print(f"  files {len(clean_market_bars(config))}")

    print("[3/8] validating processed bars")
    print(f"  wrote {validate_processed_market(config)}")

    print("[4/8] generating expanded technical features")
    print(f"  files {len(generate_technical_features(config))}")

    print("[5/8] building multi-timeframe aligned features")
    print(f"  files {len(build_aligned_features(config, base_timeframe='1h', context_timeframe='4h'))}")

    print("[6/8] processing local event/sentiment/macro layer")
    event_outputs = process_event_layer(config)
    for name, path in event_outputs.items():
        print(f"  {name}: {path}")

    print("[7/8] building agent-readable state sample")
    print(f"  wrote {build_latest_state(config)}")

    print("[8/8] running plumbing-only baseline backtest")
    decisions, summary = run_baseline_backtest(config)
    print(f"  wrote {decisions}")
    print(f"  wrote {summary}")


if __name__ == "__main__":
    main()
