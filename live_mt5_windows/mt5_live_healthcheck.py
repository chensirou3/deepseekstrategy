from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import MetaTrader5 as mt5


PROJECT_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
RUNTIME_DIR = PROJECT_ROOT / "live_runtime"
LOG_DIR = PROJECT_ROOT / "live_logs"
ENV_PATH = RUNTIME_DIR / ".env"
HEALTH_LOG = LOG_DIR / "mt5_live_healthcheck.jsonl"

DEFAULT_TERMINAL_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"
DEFAULT_LOGIN = ""
DEFAULT_SERVER = ""
SYMBOLS = [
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
TIMEFRAMES = {
    "15m": mt5.TIMEFRAME_M15,
    "1h": mt5.TIMEFRAME_H1,
    "4h": mt5.TIMEFRAME_H4,
    "1d": mt5.TIMEFRAME_D1,
}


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


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def check_env() -> dict[str, Any]:
    required = ["DEEPSEEK_API_KEY", "MT5_PASSWORD", "DISCORD_WEBHOOK_URL"]
    return {
        "env_path": str(ENV_PATH),
        "env_file_exists": ENV_PATH.exists(),
        "required": {key: bool(os.environ.get(key)) for key in required},
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro"),
        "terminal_path": os.environ.get("MT5_TERMINAL_PATH", DEFAULT_TERMINAL_PATH),
        "login": os.environ.get("MT5_LOGIN", str(DEFAULT_LOGIN)),
        "server": os.environ.get("MT5_SERVER", DEFAULT_SERVER),
    }


def check_mt5() -> dict[str, Any]:
    password = os.environ.get("MT5_PASSWORD", "")
    if not password:
        raise RuntimeError("MT5_PASSWORD is not configured")
    terminal_path = os.environ.get("MT5_TERMINAL_PATH", DEFAULT_TERMINAL_PATH)
    login_raw = os.environ.get("MT5_LOGIN", str(DEFAULT_LOGIN)).strip()
    if not login_raw:
        raise RuntimeError("MT5_LOGIN is not configured")
    login = int(login_raw)
    server = os.environ.get("MT5_SERVER", DEFAULT_SERVER)

    if not mt5.initialize(path=terminal_path, login=login, password=password, server=server, timeout=60000):
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        account = mt5.account_info()
        if account is None:
            raise RuntimeError(f"MT5 account_info failed: {mt5.last_error()}")
        symbol_results: dict[str, Any] = {}
        for symbol in SYMBOLS:
            info = mt5.symbol_info(symbol)
            if info is None:
                symbol_results[symbol] = {"ok": False, "error": f"symbol_info failed: {mt5.last_error()}"}
                continue
            if not info.visible:
                mt5.symbol_select(symbol, True)
            tf_results: dict[str, Any] = {}
            for name, timeframe in TIMEFRAMES.items():
                rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 3)
                tf_results[name] = {
                    "ok": rates is not None and len(rates) >= 2,
                    "bars": 0 if rates is None else int(len(rates)),
                }
            symbol_results[symbol] = {
                "ok": all(row["ok"] for row in tf_results.values()),
                "visible": bool(mt5.symbol_info(symbol).visible),
                "timeframes": tf_results,
            }
        return {
            "account": {
                "login": int(account.login),
                "server": account.server,
                "balance": float(account.balance),
                "equity": float(account.equity),
                "currency": account.currency,
                "leverage": int(account.leverage),
            },
            "symbols": symbol_results,
        }
    finally:
        mt5.shutdown()


def check_discord() -> dict[str, Any]:
    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "")
    if not webhook:
        return {"ok": False, "error": "DISCORD_WEBHOOK_URL is not configured"}
    payload = json.dumps({
        "content": f"**MT5 实盘环境检查**\nUTC：{utc_now()}\n结果：Discord webhook 可用。"
    }, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        webhook,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "agent-trading-lab-healthcheck/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return {"ok": response.status in (200, 204), "status": response.status}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(ENV_PATH)
    result: dict[str, Any] = {"ts": utc_now(), "ok": False}
    try:
        result["env"] = check_env()
        result["mt5"] = check_mt5()
        result["discord"] = check_discord()
        missing = [key for key, ok in result["env"]["required"].items() if not ok]
        bad_symbols = [
            symbol
            for symbol, row in result["mt5"]["symbols"].items()
            if not row.get("ok")
        ]
        result["ok"] = not missing and not bad_symbols and bool(result["discord"].get("ok"))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        append_jsonl(HEALTH_LOG, result)
        return 0 if result["ok"] else 2
    except Exception as exc:
        result["error"] = str(exc)
        print(json.dumps(result, ensure_ascii=False, indent=2), file=sys.stderr)
        append_jsonl(HEALTH_LOG, result)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
