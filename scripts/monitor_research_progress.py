from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from typing import Any


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _duration(seconds: Any) -> str:
    value = max(0, int(_safe_float(seconds)))
    return str(timedelta(seconds=value))


def _latest_progress(path: Path) -> dict[str, Any] | None:
    latest: dict[str, Any] | None = None
    completed: dict[str, Any] | None = None
    started: dict[str, Any] | None = None
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            event = row.get("event")
            if event == "started":
                started = row
            elif event == "progress":
                latest = row
            elif event == "completed":
                completed = row
    if completed and latest:
        row = dict(latest)
        row.update(completed)
        row.setdefault("step", latest.get("step"))
        row.setdefault("total_steps", latest.get("total_steps"))
        row.setdefault("percent_complete", 1.0)
    else:
        row = completed or latest or started
    if row is None:
        return None
    row = dict(row)
    row["progress_path"] = str(path)
    row["status"] = "completed" if completed else ("running" if latest else "started")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Print latest continuous research-loop progress.")
    parser.add_argument("--dir", default="reports/experiments")
    parser.add_argument("--prefix", default="continuous_reasoner_no_news")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()

    root = Path(args.dir)
    paths = sorted(root.glob(f"{args.prefix}*_progress.jsonl"))
    if not paths:
        print(f"no progress files matched: {root}/{args.prefix}*_progress.jsonl")
        return

    rows = [row for path in paths if (row := _latest_progress(path))]
    if not rows:
        print("matched progress files but found no readable progress rows")
        return
    pid_map = _load_pid_map(root, args.prefix)

    print("status timeframe pid step/total pct return trades blocked live cache eta updated file")
    for row in rows:
        experiment_id = str(row.get("experiment_id", ""))
        timeframe = str(row.get("timeframe") or _infer_timeframe(experiment_id))
        usage = row.get("agent_usage") or {}
        pid = pid_map.get(timeframe)
        pid_alive = _pid_alive(pid)
        status = str(row.get("status"))
        if status == "running" and pid is not None and not pid_alive:
            status = "stalled"
        step = int(_safe_float(row.get("step"), 0))
        total = int(_safe_float(row.get("total_steps") or row.get("total_timestamps"), 0))
        pct = _safe_float(row.get("percent_complete"), 0.0)
        total_return = _safe_float(row.get("total_return"), 0.0)
        print(
            f"{status} "
            f"{timeframe:>5} "
            f"{str(pid) if pid is not None else '-':>7} "
            f"{step}/{total} "
            f"{pct:>7.2%} "
            f"{total_return:>8.3%} "
            f"{int(_safe_float(row.get('trade_count'), 0)):>6} "
            f"{int(_safe_float(row.get('blocked_count'), 0)):>7} "
            f"{int(_safe_float(usage.get('live_call_count'), 0)):>5} "
            f"{int(_safe_float(usage.get('cache_hit_count'), 0)):>5} "
            f"{_duration(row.get('eta_seconds')):>9} "
            f"{row.get('timestamp') or row.get('started_at')} "
            f"{Path(row['progress_path']).name}"
        )
        if args.details:
            print(json.dumps(row, indent=2, ensure_ascii=False))


def _infer_timeframe(experiment_id: str) -> str:
    for timeframe in ("15min", "30min", "1h", "4h"):
        if f"_{timeframe}_" in experiment_id or experiment_id.endswith(f"_{timeframe}"):
            return timeframe
    return "?"


def _load_pid_map(progress_root: Path, prefix: str) -> dict[str, int]:
    try:
        project_root = progress_root.resolve().parents[1]
    except IndexError:
        return {}
    pid_file = project_root / "logs" / "backtests" / f"{prefix}_pids.txt"
    mapping: dict[str, int] = {}
    if not pid_file.exists():
        return mapping
    for line in pid_file.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if not parts or "pid=" not in line:
            continue
        timeframe = parts[0]
        for part in parts[1:]:
            if part.startswith("pid="):
                try:
                    mapping[timeframe] = int(part.split("=", 1)[1])
                except ValueError:
                    pass
                break
    return mapping


def _pid_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


if __name__ == "__main__":
    main()
