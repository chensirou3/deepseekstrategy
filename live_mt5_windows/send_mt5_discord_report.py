from __future__ import annotations

import json
import os
import socket
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import MetaTrader5 as mt5


PROJECT_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
RUNTIME_DIR = PROJECT_ROOT / "live_runtime"
LOG_DIR = PROJECT_ROOT / "live_logs"
STATE_PATH = RUNTIME_DIR / "mt5_live_state.json"
ENV_PATH = RUNTIME_DIR / ".env"
MONITOR_LOG = LOG_DIR / "discord_mt5_report.log"

DEFAULT_TERMINAL_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"
DEFAULT_LOGIN = ""
DEFAULT_SERVER = ""
DEFAULT_SYMBOLS = [
    "AUDUSDm",
    "BTCUSDm",
    "ETHUSDm",
    "EURUSDm",
    "GBPUSDm",
    "NZDUSDm",
    "USDCADm",
    "USDCHFm",
    "USDJPYm",
    "XAGUSDm",
    "XAUUSDm",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip().lstrip("\ufeff"), value.strip().strip('"').strip("'"))


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl_tail(path: Path, limit: int) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows[-limit:]


def count_recent_errors(path: Path, last_processed_at: str | None) -> int:
    if not path.exists() or not last_processed_at:
        return 0
    count = 0
    for row in read_jsonl_tail(path, 200):
        if str(row.get("ts", "")) >= last_processed_at:
            count += 1
    return count


def summarize_state(state: dict[str, Any]) -> dict[str, Any]:
    processed = state.get("processed_1h_symbols", {})
    last_bar = state.get("last_processed_1h_open")
    latest_symbols = processed.get(last_bar, {}) if last_bar else {}
    completed = sum(1 for row in latest_symbols.values() if row.get("status") == "completed")
    failed = sum(1 for row in latest_symbols.values() if row.get("status") == "failed")
    updated_values = [
        str(row.get("updated_at"))
        for row in latest_symbols.values()
        if row.get("updated_at")
    ]
    return {
        "last_bar": last_bar,
        "completed": completed,
        "failed": failed,
        "updated_at": max(updated_values) if updated_values else state.get("updated_at"),
    }


def mt5_snapshot() -> dict[str, Any]:
    password = os.environ.get("MT5_PASSWORD", "")
    if not password:
        raise RuntimeError("MT5_PASSWORD is not configured")

    login_raw = os.environ.get("MT5_LOGIN", str(DEFAULT_LOGIN)).strip()
    if not login_raw:
        raise RuntimeError("MT5_LOGIN is not configured")
    login = int(login_raw)
    server = os.environ.get("MT5_SERVER", DEFAULT_SERVER)
    terminal_path = os.environ.get("MT5_TERMINAL_PATH", DEFAULT_TERMINAL_PATH)
    ok = mt5.initialize(
        path=terminal_path,
        login=login,
        password=password,
        server=server,
        timeout=60000,
    )
    if not ok:
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

    try:
        account = mt5.account_info()
        if account is None:
            raise RuntimeError(f"MT5 account_info failed: {mt5.last_error()}")
        positions = mt5.positions_get() or []
        rows = []
        for position in positions:
            if position.symbol not in DEFAULT_SYMBOLS:
                continue
            info = mt5.symbol_info(position.symbol)
            clean = position.symbol.upper().removesuffix("M")
            contract = float(info.trade_contract_size) if info is not None else 0.0
            price = float(position.price_current or position.price_open)
            if clean.startswith("USD") and len(clean) == 6:
                notional_usd = abs(float(position.volume)) * contract
            else:
                notional_usd = abs(float(position.volume)) * contract * price
            rows.append({
                "symbol": position.symbol,
                "volume": float(position.volume),
                "price_open": float(position.price_open),
                "price_current": float(position.price_current),
                "profit": float(position.profit),
                "ticket": int(position.ticket),
                "notional_usd": float(notional_usd),
            })
        return {
            "login": int(account.login),
            "balance": float(account.balance),
            "equity": float(account.equity),
            "margin": float(account.margin),
            "free_margin": float(account.margin_free),
            "profit": float(account.profit),
            "positions": rows,
        }
    finally:
        mt5.shutdown()


def format_money(value: float) -> str:
    return f"{value:,.2f}"


def symbol_position_summary(positions: list[dict[str, Any]]) -> list[str]:
    by_symbol: dict[str, dict[str, float]] = {}
    for position in positions:
        row = by_symbol.setdefault(position["symbol"], {"volume": 0.0, "profit": 0.0, "notional_hint": 0.0})
        row["volume"] += position["volume"]
        row["profit"] += position["profit"]
        row["notional_hint"] += float(position.get("notional_usd") or 0.0)
    if not by_symbol:
        return ["无持仓"]
    return [
        f"{symbol}: {row['volume']:g} 手，浮盈亏 {format_money(row['profit'])}"
        for symbol, row in sorted(by_symbol.items())
    ]


def build_message() -> str:
    state = read_json(STATE_PATH)
    state_summary = summarize_state(state)
    account = mt5_snapshot()
    recent_runs = read_jsonl_tail(LOG_DIR / "mt5_live_runs.jsonl", 1)
    recent_decisions = read_jsonl_tail(LOG_DIR / "mt5_live_decisions.jsonl", 11)
    recent_errors_tail = read_jsonl_tail(LOG_DIR / "mt5_live_errors.jsonl", 5)
    last_run = recent_runs[-1] if recent_runs else {}
    recent_errors = count_recent_errors(
        LOG_DIR / "mt5_live_errors.jsonl",
        state_summary.get("updated_at"),
    )

    positions = account["positions"]
    position_lines = symbol_position_summary(positions)

    decision_lines = []
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    latency_values: list[float] = []
    served_models: set[str] = set()
    for row in recent_decisions:
        meta = row.get("call_meta", {}) or {}
        usage = meta.get("usage", {}) or {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        reasoning_tokens += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        if meta.get("latency_ms") is not None:
            latency_values.append(float(meta["latency_ms"]))
        if meta.get("served_model"):
            served_models.add(str(meta["served_model"]))

    for row in recent_decisions[-8:]:
        intent = row.get("intent", {})
        order_result = row.get("order_result") or {}
        order_note = ""
        if order_result:
            order_note = f"，订单: {order_result.get('reason') or order_result.get('retcode') or order_result.get('executed')}"
        decision_lines.append(
            f"{row.get('symbol')}: 动作 {row.get('action')}，"
            f"目标仓位 {row.get('approved_target_fraction', 0):.3f}，"
            f"置信度 {intent.get('confidence', 0):.2f}{order_note}"
        )

    exposure = 0.0
    if account["equity"]:
        exposure = max(0.0, 1.0 - account["free_margin"] / account["equity"])
    notional_exposure = 0.0
    if account["equity"]:
        notional_exposure = sum(float(row.get("notional_usd") or 0.0) for row in positions) / account["equity"]
    avg_latency = sum(latency_values) / len(latency_values) / 1000 if latency_values else 0.0
    last_error_line = "无"
    if recent_errors_tail:
        last_error = recent_errors_tail[-1]
        last_error_line = f"{last_error.get('ts')}: {last_error.get('symbol', 'system')} - {last_error.get('error')}"

    lines = [
        "**本机 MT5 实盘状态报告**",
        f"报告时间 UTC：{utc_now()}",
        f"机器名：{socket.gethostname()}",
        f"账户：{account['login']}",
        (
            "账户资金："
            f"余额 {format_money(account['balance'])}，"
            f"净值 {format_money(account['equity'])}，"
            f"浮动盈亏 {format_money(account['profit'])}"
        ),
        f"保证金：已用 {format_money(account['margin'])}，可用 {format_money(account['free_margin'])}，占用估算 {exposure:.3f}",
        (
            "最新 1h 决策 K 线："
            f"{state_summary.get('last_bar')} "
            f"完成 {state_summary.get('completed')} 个，失败 {state_summary.get('failed')} 个"
        ),
        f"最近主循环：{last_run.get('ts')}，本次处理数量 {last_run.get('result_count')}",
        f"模型：{', '.join(sorted(served_models)) if served_models else '未知'}",
        f"最近一轮 token：输入 {prompt_tokens}，输出 {completion_tokens}，reasoning {reasoning_tokens}",
        f"最近一轮平均 API 延迟：{avg_latency:.1f} 秒/标的",
        f"最新一轮之后错误数：{recent_errors}",
        f"最近错误：{last_error_line}",
        "当前持仓：",
        *[f"- {line}" for line in position_lines],
    ]
    lines.append(f"Notional exposure / equity: {notional_exposure:.3f}")
    if decision_lines:
        lines.extend(["最近决策：", *[f"- {line}" for line in decision_lines]])
    return "\n".join(lines)


def send_discord(message: str) -> None:
    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "")
    if not webhook:
        raise RuntimeError("DISCORD_WEBHOOK_URL is not configured")
    chunks = []
    current = ""
    for line in message.splitlines():
        next_value = f"{current}\n{line}" if current else line
        if len(next_value) > 1800:
            chunks.append(current)
            current = line
        else:
            current = next_value
    if current:
        chunks.append(current)
    for index, chunk in enumerate(chunks, start=1):
        content = chunk
        if len(chunks) > 1:
            content = f"{chunk}\n\n({index}/{len(chunks)})"
        payload = json.dumps({"content": content}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            webhook,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "agent-trading-lab-local-monitor/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status not in (200, 204):
                raise RuntimeError(f"Discord returned HTTP {response.status}")


def write_monitor_log(status: str, detail: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with MONITOR_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "ts": utc_now(),
            "status": status,
            "detail": detail,
        }, ensure_ascii=False) + "\n")


def main() -> int:
    load_dotenv(ENV_PATH)
    try:
        message = build_message()
        send_discord(message)
        write_monitor_log("sent", "ok")
        return 0
    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
        write_monitor_log("failed", str(exc))
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
