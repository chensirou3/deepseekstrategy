from __future__ import annotations

import argparse
from pathlib import Path

from agent_trading_lab.common.config import load_config
from agent_trading_lab.data.catalog import write_market_catalog
from agent_trading_lab.data.clean_market import clean_market_bars
from agent_trading_lab.data.validate_market import validate_processed_market
from agent_trading_lab.features.technical import generate_technical_features
from agent_trading_lab.features.alignment import build_aligned_features
from agent_trading_lab.labels.future_returns import generate_future_return_labels
from agent_trading_lab.portfolio.setup import write_portfolio_and_execution_setup
from agent_trading_lab.state.snapshot import build_latest_state
from agent_trading_lab.backtest.gap_aware import run_gap_aware_backtest
from agent_trading_lab.audit.experiment import write_experiment_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full no-news preparation.")
    parser.add_argument("--config", default="configs/full_market_no_news.toml")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    outputs = {}

    print("[1/9] building read-only source catalog")
    outputs["catalog"] = write_market_catalog(config)
    print(f"  wrote {outputs['catalog']}")

    print("[2/9] cleaning source bars into project-owned parquet")
    bars = clean_market_bars(config)
    outputs["processed_file_count"] = len(bars)
    print(f"  files {len(bars)}")

    print("[3/9] validating processed bars")
    outputs["quality_report"] = validate_processed_market(config)
    print(f"  wrote {outputs['quality_report']}")

    print("[4/9] generating expanded technical features")
    features = generate_technical_features(config)
    outputs["technical_file_count"] = len(features)
    print(f"  files {len(features)}")

    print("[5/9] building multi-timeframe aligned features")
    aligned = build_aligned_features(config, base_timeframe="1h", context_timeframe="4h")
    outputs["aligned_feature_file_count"] = len(aligned)
    print(f"  files {len(aligned)}")

    print("[6/9] generating future-return labels for evaluation only")
    labels = generate_future_return_labels(config)
    outputs["label_file_count"] = len(labels)
    print(f"  files {len(labels)}")

    print("[7/9] writing portfolio and execution research constraints")
    setup_outputs = write_portfolio_and_execution_setup(config)
    outputs.update(setup_outputs)
    for name, path in setup_outputs.items():
        print(f"  {name}: {path}")

    print("[8/9] building no-news agent-readable state sample")
    outputs["latest_state"] = build_latest_state(config)
    print(f"  wrote {outputs['latest_state']}")

    print("[9/9] running gap-aware plumbing backtest and experiment manifest")
    decisions, equity, summary = run_gap_aware_backtest(config)
    outputs["gap_aware_decisions"] = decisions
    outputs["gap_aware_equity"] = equity
    outputs["gap_aware_summary"] = summary
    manifest = write_experiment_manifest(config, outputs)
    outputs["experiment_manifest"] = manifest
    print(f"  wrote {decisions}")
    print(f"  wrote {equity}")
    print(f"  wrote {summary}")
    print(f"  wrote {manifest}")


if __name__ == "__main__":
    main()
