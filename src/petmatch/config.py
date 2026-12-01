"""Load params.yaml (the single source of truth for pipeline settings)."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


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
        "processed": d / "processed",
        "artifacts": ROOT / params["data"]["artifacts_dir"],
        "reports": ROOT / params["data"]["reports_dir"],
    }
