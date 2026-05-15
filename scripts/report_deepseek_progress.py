from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent_trading_lab.common.config import load_config, resolve_project_path


def _safe(value: str) -> str:
    return ''.join(ch if ch.isalnum() or ch in {'_', '-'} else '_' for ch in value)


def _read_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding='utf-8'))


def main() -> None:
    parser = argparse.ArgumentParser(description='Report progress for a DeepSeek batched research run.')
    parser.add_argument('--config', default='configs/full_market_no_news.toml')
    parser.add_argument('--run-prefix', required=True)
    args = parser.parse_args()
    config = load_config(Path(args.config))
    experiment_dir = resolve_project_path(config['outputs'].get('experiment_dir', 'reports/experiments'))
    progress_path = experiment_dir / f'{_safe(args.run_prefix)}_batches.jsonl'
    records = []
    if progress_path.exists():
        for line in progress_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                records.append(json.loads(line))
    latest = {}
    for row in records:
        latest[row.get('batch_id')] = row
    status_counts = {}
    completed_rows = 0
    decisions = 0
    source_counts = {}
    decision_counts = {}
    latest_rows = list(latest.values())
    for row in latest_rows:
        status = str(row.get('status', 'unknown'))
        status_counts[status] = status_counts.get(status, 0) + 1
        if status in {'completed', 'skipped_existing'}:
            completed_rows += int(row.get('row_count') or 0)
            summary = _read_json(row.get('summary_path', ''))
            decisions += int(summary.get('decision_rows') or 0)
            for k, v in (summary.get('source_agent_counts') or {}).items():
                source_counts[k] = source_counts.get(k, 0) + int(v)
            for k, v in (summary.get('decision_counts') or {}).items():
                decision_counts[k] = decision_counts.get(k, 0) + int(v)
    report = {
        'run_prefix': args.run_prefix,
        'progress_path': str(progress_path),
        'record_count': len(records),
        'unique_batches_seen': len(latest),
        'status_counts': status_counts,
        'completed_rows': completed_rows,
        'completed_decision_rows': decisions,
        'source_agent_counts': source_counts,
        'decision_counts': decision_counts,
        'last_records': records[-5:],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
