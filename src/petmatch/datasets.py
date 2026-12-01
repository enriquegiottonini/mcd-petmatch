"""Training and validation photos, from DogFaceNet and (optionally) PetFinder.

Pure Python (no torch), so the bookkeeping can be tested on its own.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from petmatch.config import paths
from petmatch.data import list_images
from petmatch.splits import split_val

PETFINDER_MODES = ("none", "full", "head", "dog")  # none = DogFaceNet only


def petfinder_root(p: dict[str, Path], mode: str) -> Path:
    """Where the PetFinder photos for `mode` live: the originals, or cropped copies."""
    if mode == "full":
        return p["petfinder"]
    root = p["crops"] / mode
    if not root.exists():
        raise SystemExit(
            f"no cropped photos in {root}. Run `python -m petmatch.crop --target {mode} --apply` "
            f"(it needs boxes/petfinder_{mode}.json from the detect step)."
        )
    return root


def training_records(params: dict, petfinder: str = "none") -> dict:
    """Photos for training and for validation (model selection).

    Returns {"train": (files, keys), "val": {name: (files, labels)}}. Training keys are
    namespaced ("dfn:<dog>", "pf:<dog>") so a DogFaceNet dog and a PetFinder dog can never
    share a class. Validation dogs are held out of training and never overlap the test dogs.
    """
    if petfinder not in PETFINDER_MODES:
        raise ValueError(f"petfinder must be one of {PETFINDER_MODES}, got {petfinder!r}")
    t, p = params["train"], paths(params)

    files, labels = list_images(p["interim"])
    labels = np.asarray(labels)
    split = json.loads((p["processed"] / "split.json").read_text())
    train_ids, val_ids = split_val(split["train"], t["val_frac"], t["seed"])
    tr, va = np.isin(labels, train_ids), np.isin(labels, val_ids)

    train_files = [f for f, m in zip(files, tr, strict=True) if m]
    train_keys = [f"dfn:{lab}" for lab in labels[tr]]
    val = {"dogfacenet": ([f for f, m in zip(files, va, strict=True) if m], labels[va])}

    if petfinder != "none":
        root = petfinder_root(p, petfinder)
        index = json.loads((p["processed"] / "petfinder_index.json").read_text())
        pf = json.loads((p["processed"] / "petfinder_split.json").read_text())
        pf_labels = np.asarray(index["labels"])
        pf_files = [root / rel for rel in index["paths"]]
        for ids, into_train in ((pf["train"], True), (pf["val"], False)):
            keep = np.isin(pf_labels, ids)
            chosen = [f for f, m in zip(pf_files, keep, strict=True) if m]
            if into_train:
                train_files += chosen
                train_keys += [f"pf:{lab}" for lab in pf_labels[keep]]
            else:
                val["petfinder"] = (chosen, pf_labels[keep])

    return {"train": (train_files, train_keys), "val": val}
