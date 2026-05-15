from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import traceback
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_trading_lab.backtest.research_loop import run_research_loop
from agent_trading_lab.common.config import load_config, resolve_project_path
from scripts.run_deepseek_batched_research import BatchSpec, build_batches, write_aggregate


def _csv(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [x.strip().upper() for x in value.split(',') if x.strip()]


def _timeframes(value: str | None, config: dict) -> list[str]:
    if value:
        return [x.strip() for x in value.split(',') if x.strip()]
    return [str(config.get('backtest', {}).get('timeframe', '1h'))]


def _safe(value: str) -> str:
    return ''.join(ch if ch.isalnum() or ch in {'_', '-'} else '_' for ch in value)


def _append_jsonl(path: Path, row: dict[str, Any], lock: threading.Lock) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        with path.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')


def _load_done(progress_path: Path) -> set[str]:
    done: set[str] = set()
    if not progress_path.exists():
        return done
    for line in progress_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get('status') in {'completed', 'skipped_existing'}:
            done.add(str(row.get('batch_id')))
    return done


def _summary_path(config: dict, batch_id: str) -> Path:
    report_dir = resolve_project_path(config['outputs'].get('backtest_report_dir', 'reports/backtest'))
    return report_dir / f'{_safe(batch_id)}_summary.json'


def _run_one(config: dict, batch: BatchSpec, batch_index: int, total: int) -> dict[str, Any]:
    paths = run_research_loop(
        config,
        agent_type='deepseek',
        symbols=[batch.symbol],
        timeframe=batch.timeframe,
        context_timeframe=batch.context_timeframe,
        start=batch.start,
        end=batch.end,
        limit_rows=0,
        stride=1,
        experiment_id=batch.batch_id,
    )
    return {
        'status': 'completed',
        'batch_index': batch_index,
        'batch_total': total,
        'batch_id': batch.batch_id,
        'symbol': batch.symbol,
        'timeframe': batch.timeframe,
        'row_count': batch.row_count,
        'start': batch.start,
        'end': batch.end,
        'summary_path': str(paths['summary']),
        'manifest_path': str(paths['manifest']),
        'timestamp': datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Run DeepSeek no-news research tests with concurrent batch workers.')
    parser.add_argument('--config', default='configs/full_market_no_news.toml')
    parser.add_argument('--run-prefix', required=True)
    parser.add_argument('--symbols', default=None)
    parser.add_argument('--timeframes', default=None)
    parser.add_argument('--context-timeframe', default=None)
    parser.add_argument('--rows-per-symbol', type=int, default=5000)
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--start', default=None)
    parser.add_argument('--end', default=None)
    parser.add_argument('--max-batches', type=int, default=0)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max-live-calls-per-run', type=int, default=None)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()

    config = load_config(Path(args.config))
    symbols = _csv(args.symbols) or [str(s).upper() for s in config['backtest']['symbols']]
    timeframes = _timeframes(args.timeframes, config)
    context_timeframe = args.context_timeframe or config.get('state', {}).get('context_timeframe', '4h')
    config.setdefault('model', {}).setdefault('deepseek', {})['max_live_calls_per_run'] = int(args.max_live_calls_per_run or max(args.batch_size, 1))

    planned = build_batches(
        config,
        symbols=symbols,
        timeframes=timeframes,
        context_timeframe=context_timeframe,
        rows_per_symbol=args.rows_per_symbol,
        batch_size=args.batch_size,
        stride=args.stride,
        start=args.start,
        end=args.end,
        run_prefix=args.run_prefix,
    )
    if args.max_batches > 0:
        planned_to_run = planned[:args.max_batches]
    else:
        planned_to_run = planned

    experiment_dir = resolve_project_path(config['outputs'].get('experiment_dir', 'reports/experiments'))
    progress_path = experiment_dir / f'{_safe(args.run_prefix)}_batches.jsonl'
    lock = threading.Lock()
    done = _load_done(progress_path) if args.resume else set()
    runnable: list[tuple[int, BatchSpec]] = []
    for idx, batch in enumerate(planned_to_run, start=1):
        summary_path = _summary_path(config, batch.batch_id)
        if args.resume and (batch.batch_id in done or summary_path.exists()):
            if batch.batch_id not in done:
                _append_jsonl(progress_path, {
                    'status': 'skipped_existing',
                    'batch_index': idx,
                    'batch_total': len(planned_to_run),
                    'batch_id': batch.batch_id,
                    'symbol': batch.symbol,
                    'timeframe': batch.timeframe,
                    'row_count': batch.row_count,
                    'summary_path': str(summary_path),
                    'timestamp': datetime.now(timezone.utc).isoformat(),
                }, lock)
            continue
        runnable.append((idx, batch))

    print(f'planned_batches: {len(planned)}', flush=True)
    print(f'planned_rows: {sum(b.row_count for b in planned)}', flush=True)
    print(f'running_batches: {len(runnable)}', flush=True)
    print(f'workers: {args.workers}', flush=True)
    print(f'progress: {progress_path}', flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(_run_one, dict(config), batch, idx, len(planned_to_run)): (idx, batch) for idx, batch in runnable}
        for fut in as_completed(futures):
            idx, batch = futures[fut]
            try:
                row = fut.result()
                _append_jsonl(progress_path, row, lock)
                print(f"[{idx}/{len(planned_to_run)}] completed {batch.batch_id}", flush=True)
            except Exception as exc:
                row = {
                    'status': 'failed',
                    'batch_index': idx,
                    'batch_total': len(planned_to_run),
                    'batch_id': batch.batch_id,
                    'symbol': batch.symbol,
                    'timeframe': batch.timeframe,
                    'row_count': batch.row_count,
                    'start': batch.start,
                    'end': batch.end,
                    'error': str(exc)[:1000],
                    'traceback': traceback.format_exc(limit=5),
                    'timestamp': datetime.now(timezone.utc).isoformat(),
                }
                _append_jsonl(progress_path, row, lock)
                print(f"[{idx}/{len(planned_to_run)}] failed {batch.batch_id}: {exc}", flush=True)
    aggregate = write_aggregate(config, args.run_prefix, progress_path, planned)
    print(f'aggregate: {aggregate}', flush=True)


if __name__ == '__main__':
    main()
