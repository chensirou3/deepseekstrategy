from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import traceback
from typing import Any

import pandas as pd

from agent_trading_lab.backtest.research_loop import _load_frame, run_research_loop
from agent_trading_lab.common.config import load_config, resolve_project_path


@dataclass(frozen=True)
class BatchSpec:
    batch_id: str
    symbol: str
    timeframe: str
    context_timeframe: str
    start: str
    end: str
    row_count: int
    index_start: int
    index_end: int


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


def _iso(ts: Any) -> str:
    return pd.Timestamp(ts).isoformat()


def build_batches(
    config: dict,
    *,
    symbols: list[str],
    timeframes: list[str],
    context_timeframe: str,
    rows_per_symbol: int,
    batch_size: int,
    stride: int,
    start: str | None,
    end: str | None,
    run_prefix: str,
) -> list[BatchSpec]:
    batches: list[BatchSpec] = []
    for timeframe in timeframes:
        for symbol in symbols:
            df = _load_frame(
                config,
                symbol,
                timeframe,
                context_timeframe,
                start=start,
                end=end,
                limit_rows=0,
                stride=stride,
            )
            if rows_per_symbol > 0:
                df = df.tail(rows_per_symbol).reset_index(drop=True)
            if df.empty:
                continue
            for offset in range(0, len(df), batch_size):
                chunk = df.iloc[offset:offset + batch_size]
                batch_no = len(batches) + 1
                batch_id = f"{_safe(run_prefix)}_{_safe(timeframe)}_{symbol}_{batch_no:06d}_{offset:07d}_{offset + len(chunk) - 1:07d}"
                batches.append(BatchSpec(
                    batch_id=batch_id,
                    symbol=symbol,
                    timeframe=timeframe,
                    context_timeframe=context_timeframe,
                    start=_iso(chunk['timestamp'].iloc[0]),
                    end=_iso(chunk['timestamp'].iloc[-1]),
                    row_count=int(len(chunk)),
                    index_start=int(offset),
                    index_end=int(offset + len(chunk) - 1),
                ))
    return batches


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + '\n')


def _summary_path(config: dict, batch_id: str) -> Path:
    report_dir = resolve_project_path(config['outputs'].get('backtest_report_dir', 'reports/backtest'))
    return report_dir / f'{_safe(batch_id)}_summary.json'


def _read_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def write_aggregate(config: dict, run_prefix: str, progress_path: Path, planned: list[BatchSpec]) -> Path:
    records = []
    if progress_path.exists():
        for line in progress_path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                records.append(json.loads(line))
    latest_by_batch: dict[str, dict[str, Any]] = {}
    for record in records:
        latest_by_batch[str(record.get('batch_id'))] = record
    status_counts: dict[str, int] = {}
    for record in latest_by_batch.values():
        status = str(record.get('status', 'unknown'))
        status_counts[status] = status_counts.get(status, 0) + 1

    completed = [r for r in latest_by_batch.values() if r.get('status') in {'completed', 'skipped_existing'}]
    total_decisions = 0
    total_equity_rows = 0
    source_counts: dict[str, int] = {}
    decision_counts: dict[str, int] = {}
    for record in completed:
        summary = _read_summary(Path(record.get('summary_path', '')))
        total_decisions += int(summary.get('decision_rows') or 0)
        total_equity_rows += int(summary.get('equity_rows') or 0)
        for key, value in (summary.get('source_agent_counts') or {}).items():
            source_counts[key] = source_counts.get(key, 0) + int(value)
        for key, value in (summary.get('decision_counts') or {}).items():
            decision_counts[key] = decision_counts.get(key, 0) + int(value)

    experiment_dir = resolve_project_path(config['outputs'].get('experiment_dir', 'reports/experiments'))
    experiment_dir.mkdir(parents=True, exist_ok=True)
    out = experiment_dir / f'{_safe(run_prefix)}_aggregate.json'
    payload = {
        'run_prefix': run_prefix,
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'planned_batches': len(planned),
        'planned_rows': sum(b.row_count for b in planned),
        'status_counts': status_counts,
        'completed_decision_rows': total_decisions,
        'completed_equity_rows': total_equity_rows,
        'source_agent_counts': source_counts,
        'decision_counts': decision_counts,
        'progress_path': str(progress_path),
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='Run DeepSeek no-news research tests in resumable batches.')
    parser.add_argument('--config', default='configs/full_market_no_news.toml')
    parser.add_argument('--run-prefix', required=True)
    parser.add_argument('--symbols', default=None)
    parser.add_argument('--timeframes', default=None, help='Comma-separated, e.g. 15min,30min,1h,4h. Defaults to backtest timeframe.')
    parser.add_argument('--context-timeframe', default=None)
    parser.add_argument('--rows-per-symbol', type=int, default=5000, help='Tail rows per symbol/timeframe. 0 means all usable rows.')
    parser.add_argument('--batch-size', type=int, default=25)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--start', default=None)
    parser.add_argument('--end', default=None)
    parser.add_argument('--max-batches', type=int, default=0, help='0 means no limit.')
    parser.add_argument('--max-live-calls-per-run', type=int, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-on-error', action='store_true')
    args = parser.parse_args()

    config = load_config(Path(args.config))
    symbols = _csv(args.symbols) or [str(s).upper() for s in config['backtest']['symbols']]
    timeframes = _timeframes(args.timeframes, config)
    context_timeframe = args.context_timeframe or config.get('state', {}).get('context_timeframe', '4h')
    if args.max_live_calls_per_run is not None:
        config.setdefault('model', {}).setdefault('deepseek', {})['max_live_calls_per_run'] = int(args.max_live_calls_per_run)
    else:
        config.setdefault('model', {}).setdefault('deepseek', {})['max_live_calls_per_run'] = max(int(args.batch_size), 1)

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
    print(f'planned_batches: {len(planned)}')
    print(f'planned_rows: {sum(b.row_count for b in planned)}')
    print(f'running_batches: {len(planned_to_run)}')
    print(f'progress: {progress_path}')

    for idx, batch in enumerate(planned_to_run, start=1):
        summary_path = _summary_path(config, batch.batch_id)
        if args.resume and summary_path.exists():
            _append_jsonl(progress_path, {
                'status': 'skipped_existing',
                'batch_index': idx,
                'batch_id': batch.batch_id,
                'symbol': batch.symbol,
                'timeframe': batch.timeframe,
                'row_count': batch.row_count,
                'summary_path': str(summary_path),
                'timestamp': datetime.now(timezone.utc).isoformat(),
            })
            print(f'[{idx}/{len(planned_to_run)}] skipped {batch.batch_id}')
            continue
        try:
            print(f'[{idx}/{len(planned_to_run)}] running {batch.batch_id} {batch.symbol} {batch.timeframe} {batch.start} -> {batch.end}')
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
            _append_jsonl(progress_path, {
                'status': 'completed',
                'batch_index': idx,
                'batch_id': batch.batch_id,
                'symbol': batch.symbol,
                'timeframe': batch.timeframe,
                'row_count': batch.row_count,
                'start': batch.start,
                'end': batch.end,
                'summary_path': str(paths['summary']),
                'manifest_path': str(paths['manifest']),
                'timestamp': datetime.now(timezone.utc).isoformat(),
            })
        except Exception as exc:
            _append_jsonl(progress_path, {
                'status': 'failed',
                'batch_index': idx,
                'batch_id': batch.batch_id,
                'symbol': batch.symbol,
                'timeframe': batch.timeframe,
                'row_count': batch.row_count,
                'start': batch.start,
                'end': batch.end,
                'error': str(exc)[:1000],
                'traceback': traceback.format_exc(limit=5),
                'timestamp': datetime.now(timezone.utc).isoformat(),
            })
            print(f'[{idx}/{len(planned_to_run)}] failed {batch.batch_id}: {exc}')
            if args.stop_on_error:
                raise
    aggregate = write_aggregate(config, args.run_prefix, progress_path, planned)
    print(f'aggregate: {aggregate}')


if __name__ == '__main__':
    main()
