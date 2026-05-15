from __future__ import annotations

from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from agent_trading_lab.common.config import resolve_project_path


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def write_experiment_manifest(config: dict, outputs: dict[str, Any]) -> Path:
    out_dir = resolve_project_path(config["outputs"].get("experiment_dir", "reports/experiments"))
    out_dir.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(_stable_json(config).encode("utf-8")).hexdigest()[:16]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest = {
        "experiment_id": f"{config['project']['name']}_{timestamp}_{config_hash}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project": config.get("project", {}),
        "config_hash": config_hash,
        "news_layer_enabled": bool(config.get("project", {}).get("news_layer_enabled", False)),
        "outputs": {k: str(v) for k, v in outputs.items()},
        "note": "No-news preparation manifest. News/event layer is intentionally excluded from this run.",
    }
    path = out_dir / f"{manifest['experiment_id']}.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    latest = out_dir / "latest_no_news_manifest.json"
    latest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path
