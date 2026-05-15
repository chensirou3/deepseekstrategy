from __future__ import annotations

import argparse
from pathlib import Path

from agent_trading_lab.common.config import load_config, resolve_project_path
from agent_trading_lab.agents.technical import run_technical_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the no-news Technical Agent prototype.")
    parser.add_argument("--config", default="configs/full_market_no_news.toml")
    parser.add_argument("--state", default="data/state/latest_state.json")
    parser.add_argument("--agent", default=None, choices=["rule", "deepseek", "deepseek_dry_run"], help="Override [agents].active_technical_agent")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    if args.agent:
        config.setdefault("agents", {})["active_technical_agent"] = args.agent
    outputs = run_technical_agent(config, resolve_project_path(args.state))
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
