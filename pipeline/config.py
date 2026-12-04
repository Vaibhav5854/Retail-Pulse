"""Load YAML settings and resolve paths relative to the repository root."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# pipeline/config.py -> repository root is one folder up
REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(name: str = "data.yaml", config_dir: Path | None = None) -> dict[str, Any]:
    """Read config/<name> and return it as a dictionary."""
    path = (config_dir or REPO_ROOT / "config") / name
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def repo_path(relative: str | Path, root: Path | None = None) -> Path:
    """Turn a path from the config (relative to the repo root) into an absolute path."""
    p = Path(relative)
    return p if p.is_absolute() else (root or REPO_ROOT) / p
