"""Load params.yaml (the single source of truth for pipeline settings)."""

from __future__ import annotations

import os
from pathlib import Path

import yaml


def _find_root() -> Path:
    """Project root = where params.yaml lives. `parents[2]` only holds for an editable
    install; in Docker the package sits in site-packages, so honour PETMATCH_ROOT or the cwd."""
    if os.environ.get("PETMATCH_ROOT"):
        return Path(os.environ["PETMATCH_ROOT"])
    if (Path.cwd() / "params.yaml").exists():
        return Path.cwd()
    return Path(__file__).resolve().parents[2]


ROOT = _find_root()


def load_params(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "params.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def paths(params: dict) -> dict[str, Path]:
    d = ROOT / params["data"]["dir"]
    return {
        "raw": d / "raw",
        "interim": d / "interim" / "dogfacenet",
        "petfinder_zip": d / "raw" / params["petfinder"]["zip_name"],
        "petfinder": d / "interim" / "petfinder",
        "crops": d / "interim" / "petfinder_crops",
        "boxes": ROOT / "boxes",
        "processed": d / "processed",
        "artifacts": ROOT / params["data"]["artifacts_dir"],
        "reports": ROOT / params["data"]["reports_dir"],
    }
