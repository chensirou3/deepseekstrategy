from __future__ import annotations

from pathlib import Path
import os

from agent_trading_lab.common.config import project_root


def load_dotenv(path: str | Path | None = None, override: bool = False) -> dict[str, str]:
    env_path = Path(path) if path is not None else project_root() / ".env"
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not override and key in os.environ:
            loaded[key] = os.environ[key]
            continue
        os.environ[key] = value
        loaded[key] = value
    return loaded
