from __future__ import annotations

from pathlib import Path
import tomllib
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = project_root() / cfg_path
    with cfg_path.open("rb") as fh:
        return tomllib.load(fh)


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return project_root() / p
