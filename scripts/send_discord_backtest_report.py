#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = [
    {
        "label": "1h single-symbol fresh",
        "experiment_id": "deepseek_v4pro_2020_20260506T223525Z_1h_11symbols_fresh_fullyear",
        "pid": "2011699",
    },
    {
        "label": "4h portfolio-batch 2023",
        "experiment_id": "deepseek_v4pro_2023_20260508T163200Z_4h_11symbols_batch_fullyear",
        "pid": "2030676",
    },
    {
        "label": "4h portfolio-batch-memory 2023",
        "experiment_id": "deepseek_v4pro_2023_20260508T171934Z_4h_11symbols_batch_memory_fullyear",
        "pid": "2033515",
    },
    {
        "label": "4h portfolio-batch-memory long-short 2023",
        "experiment_id": "deepseek_v4pro_2023_20260509T011151Z_4h_11symbols_batch_memory_longshort_fullyear",
        "pid": "2037683",
    },
    {
        "label": "4h memory no-crypto 2022",
        "experiment_id": "deepseek_v4pro_2022_20260514T175111Z_4h_9symbols_no_crypto_batch_memory",
        "pid": "2089564",
    },
    {
        "label": "4h memory no-crypto long-short 2022",
        "experiment_id": "deepseek_v4pro_2022_20260514T175111Z_4h_9symbols_no_crypto_batch_memory_longshort",
        "pid": "2089565",
    },
]


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def read_last_jsonl(path: Path) -> dict:
    last = None
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                last = json.loads(line)
    return last or {}


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def progress_stats(path: Path) -> dict[str, object]:
    stats: dict[str, object] = {
        "count": 0,
        "max_drawdown": None,
        "last_progress": {},
    }
    if not path.exists():
        return stats

    max_drawdown = None
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            count += 1
            try:
                row = json.loads(line)
                if row.get("event") == "progress":
                    stats["last_progress"] = row
                drawdown = row.get("drawdown")
                if drawdown is not None:
                    value = float(drawdown)
                    max_drawdown = value if max_drawdown is None else min(max_drawdown, value)
            except Exception:
                continue
    stats["count"] = count
    stats["max_drawdown"] = max_drawdown
    return stats


def fmt_pct(value: object) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except Exception:
        return "n/a"


def fmt_hours(seconds: object) -> str:
    try:
        hours = float(seconds) / 3600.0
    except Exception:
        return "n/a"
    if hours < 48:
        return f"{hours:.1f}h"
    return f"{hours / 24.0:.1f}d"


def process_status(pid: str) -> str:
    result = subprocess.run(
        ["ps", "-p", pid, "-o", "pid=,etime=,stat=,rss="],
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() or "not running"


def experiment_block(item: dict[str, str]) -> str:
    experiment_id = item["experiment_id"]
    progress_path = PROJECT_ROOT / "reports" / "experiments" / f"{experiment_id}_progress.jsonl"
    llm_log_path = PROJECT_ROOT / "logs" / "llm_calls" / f"{experiment_id}.jsonl"
    progress = read_last_jsonl(progress_path)
    stats = progress_stats(progress_path)
    summary = progress.get("summary") or {}
    last_progress = stats.get("last_progress") or {}
    display = progress if progress.get("event") != "completed" else last_progress
    total_return = progress.get("total_return")
    if total_return is None:
        total_return = summary.get("total_return", display.get("total_return"))
    current_drawdown = progress.get("drawdown")
    if current_drawdown is None:
        current_drawdown = display.get("drawdown")
    max_drawdown = summary.get("max_drawdown", stats.get("max_drawdown"))
    step = progress.get("step")
    total_steps = progress.get("total_steps")
    if step is None:
        step = display.get("step") or summary.get("equity_rows")
    if total_steps is None:
        total_steps = display.get("total_steps") or summary.get("equity_rows")
    percent_complete = progress.get("percent_complete")
    if percent_complete is None and progress.get("event") == "completed":
        percent_complete = 1.0
    data_timestamp = progress.get("data_timestamp") or display.get("data_timestamp") or summary.get("last_timestamp")
    llm_calls = count_jsonl(llm_log_path)
    usage = progress.get("agent_usage") or display.get("agent_usage") or {}
    return (
        f"**{item['label']}**\n"
        f"Experiment: `{experiment_id}`\n"
        f"Process: `{process_status(item['pid'])}`\n"
        f"Event: `{progress.get('event') or 'n/a'}`  "
        f"Step: `{step}/{total_steps}` "
        f"({fmt_pct(percent_complete)})  "
        f"ETA: `{fmt_hours(progress.get('eta_seconds'))}`\n"
        f"Data time: `{data_timestamp or 'n/a'}`\n"
        f"Return: `{fmt_pct(total_return)}`  "
        f"Current DD: `{fmt_pct(current_drawdown)}`  "
        f"Max DD so far: `{fmt_pct(max_drawdown)}`\n"
        f"Live calls(progress): `{usage.get('live_call_count')}`  "
        f"LLM log lines: `{llm_calls}`  Cache hits: `{usage.get('cache_hit_count')}`"
    )


def build_message() -> str:
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    blocks = [experiment_block(item) for item in EXPERIMENTS]
    return "**Backtest status report**\n" f"UTC: `{generated}`\n\n" + "\n\n".join(blocks)


def build_messages(max_chars: int = 1800) -> list[str]:
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    header = "**Backtest status report**\n" f"UTC: `{generated}`"
    chunks: list[str] = []
    current = header
    for item in EXPERIMENTS:
        block = experiment_block(item)
        candidate = current + "\n\n" + block
        if len(candidate) > max_chars and current != header:
            chunks.append(current)
            current = header + "\n\n" + block
        else:
            current = candidate
    chunks.append(current)
    if len(chunks) > 1:
        total = len(chunks)
        chunks = [f"{chunk}\n\nPart `{index}/{total}`" for index, chunk in enumerate(chunks, start=1)]
    return chunks


def _post_discord(content: str) -> None:
    webhook = os.environ.get("DISCORD_WEBHOOK_URL")
    if not webhook:
        raise RuntimeError("DISCORD_WEBHOOK_URL is not configured")
    payload = json.dumps({"content": content}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        webhook,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "agent-trading-lab-monitor/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        if response.status not in {200, 204}:
            raise RuntimeError(f"Discord returned HTTP {response.status}")


def send_discord(content: str | list[str]) -> None:
    chunks = [content] if isinstance(content, str) else content
    for chunk in chunks:
        _post_discord(chunk)


def main() -> None:
    load_env(PROJECT_ROOT / ".env")
    send_discord(build_messages())
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), "sent")


if __name__ == "__main__":
    main()
