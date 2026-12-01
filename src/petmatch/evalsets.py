"""Named evaluation sets: (image files, identity labels) pairs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from petmatch.config import paths
from petmatch.data import list_images


def subsample_dogs(
    files: list[Path], labels: np.ndarray, max_dogs: int | None, seed: int
) -> tuple[list[Path], np.ndarray]:
    """Keep ALL photos of a random subset of dogs (never partial dogs), deterministically."""
    labels = np.asarray(labels).astype(str)
    dogs = sorted(set(labels))
    if max_dogs is None or max_dogs >= len(dogs):
        return list(files), labels
    picked = np.random.default_rng(seed).choice(dogs, size=max_dogs, replace=False)
    chosen = {str(d) for d in picked}
    keep = [i for i, lab in enumerate(labels) if lab in chosen]
    return [files[i] for i in keep], labels[keep]


def first_dogs(
    files: list[Path], labels: np.ndarray, n: int
) -> tuple[list[Path], np.ndarray]:
    """Keep all photos of the first `n` distinct dogs, in order of appearance (cheap trials)."""
    labels = np.asarray(labels).astype(str)
    chosen = set(list(dict.fromkeys(labels))[:n])
    keep = [i for i, lab in enumerate(labels) if lab in chosen]
    return [files[i] for i in keep], labels[keep]


def map_to_crops(
    files: list[Path], source_root: Path, crops_root: Path, target: str
) -> list[Path]:
    """Point each photo at its cropped copy: <crops_root>/<target>/<path inside the source>."""
    return [crops_root / target / f.relative_to(source_root) for f in files]


def load_eval_sets(
    params: dict, names: list[str] | None = None, key: str = "sets"
) -> dict[str, tuple[list[Path], np.ndarray]]:
    """Load eval sets: params["eval"]["sets"], or params["crop"]["sets"] when key="crop_sets".

    A set may name a `base` set and a `crop` target ("face" / "dog"): it then uses the same
    dogs and photos as the base, replaced by their cropped copies.
    """
    p = paths(params)
    seed = params["eval"]["seed"]
    sets: dict[str, tuple[list[Path], np.ndarray]] = {}
    configured = params["crop"]["sets"] if key == "crop_sets" else params["eval"]["sets"]
    for name, cfg in configured.items():
        if names is not None and name not in names:
            continue
        base = cfg.get("base", name)
        if base == "dogfacenet_val":
            files, labels = list_images(p["interim"])
            split = json.loads((p["processed"] / "split.json").read_text())
            mask = np.isin(labels, split["test"])
            files = [f for f, m in zip(files, mask, strict=True) if m]
            labels = np.asarray(labels)[mask]
        elif base == "petfinder":
            index = json.loads((p["processed"] / "petfinder_index.json").read_text())
            files = [p["petfinder"] / x for x in index["paths"]]
            labels = np.asarray(index["labels"])
        else:
            raise KeyError(f"unknown eval set {base!r}")
        files, labels = subsample_dogs(files, labels, cfg.get("max_dogs"), seed)
        if cfg.get("first_dogs"):
            files, labels = first_dogs(files, labels, cfg["first_dogs"])
        if cfg.get("crop"):
            files = map_to_crops(files, p["petfinder"], p["crops"], cfg["crop"])
        sets[name] = (files, labels)
    return sets
