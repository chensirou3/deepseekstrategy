from __future__ import annotations

import argparse
from pathlib import Path

from agent_trading_lab.common.config import load_config
from agent_trading_lab.data.catalog import write_market_catalog
from agent_trading_lab.data.clean_market import clean_market_bars
from agent_trading_lab.data.validate_market import validate_processed_market
from agent_trading_lab.features.technical import generate_technical_features
from agent_trading_lab.state.snapshot import build_latest_state
from agent_trading_lab.backtest.baseline import run_baseline_backtest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the phase-1 minimal data loop.")
    parser.add_argument("--config", default="configs/minimal_crypto_1h.toml")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    print("[1/6] building read-only source catalog")
    catalog = write_market_catalog(config)
    print(f"  wrote {catalog}")

    print("[2/6] cleaning source bars into project-owned parquet")
    bars = clean_market_bars(config)
    for p in bars:
        print(f"  wrote {p}")

    print("[3/6] validating processed bars")
    quality = validate_processed_market(config)
    print(f"  wrote {quality}")

    print("[4/6] generating leak-safe technical features")
    features = generate_technical_features(config)
    for p in features:
        print(f"  wrote {p}")

    print("[5/6] building agent-readable state sample")
    state = build_latest_state(config)
    print(f"  wrote {state}")

    print("[6/6] running plumbing-only baseline backtest")
    decisions, summary = run_baseline_backtest(config)
    print(f"  wrote {decisions}")
    print(f"  wrote {summary}")


if __name__ == "__main__":
    main()
