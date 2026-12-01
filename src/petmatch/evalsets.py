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


def load_eval_sets(params: dict) -> dict[str, tuple[list[Path], np.ndarray]]:
    p = paths(params)
    seed = params["eval"]["seed"]
    sets: dict[str, tuple[list[Path], np.ndarray]] = {}
    for name, cfg in params["eval"]["sets"].items():
        if name == "dogfacenet_val":
            files, labels = list_images(p["interim"])
            split = json.loads((p["processed"] / "split.json").read_text())
            mask = np.isin(labels, split["test"])
            files = [f for f, m in zip(files, mask, strict=True) if m]
            labels = np.asarray(labels)[mask]
        elif name == "petfinder":
            index = json.loads((p["processed"] / "petfinder_index.json").read_text())
            files = [p["petfinder"] / x for x in index["paths"]]
            labels = np.asarray(index["labels"])
        else:
            raise KeyError(f"unknown eval set {name!r}")
        sets[name] = subsample_dogs(files, labels, cfg.get("max_dogs"), seed)
    return sets
