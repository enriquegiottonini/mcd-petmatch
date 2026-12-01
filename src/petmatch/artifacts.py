"""Torch-free helpers for identifying model files."""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_digest(path: Path) -> str:
    """First 8 hex chars of the file's SHA-256: the version tag carried in model names."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]
