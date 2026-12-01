"""Identity-disjoint train/test split.

Splitting by *dog* (not by image) is what makes evaluation open-set: test dogs are never
seen in training, which mirrors the real use case (a lost dog the system has never met).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from petmatch.config import load_params, paths
from petmatch.data import list_images


def split_identities(
    labels: list[str], test_frac: float = 0.2, seed: int = 42, min_images: int = 2
) -> dict[str, list[str]]:
    """Return {"train": [...], "test": [...]} lists of identity labels.

    Dogs with fewer than `min_images` photos cannot be queried, so they go to train only.
    """
    counts = Counter(labels)
    evaluable = sorted(i for i, c in counts.items() if c >= min_images)
    rare = sorted(i for i, c in counts.items() if c < min_images)

    order = np.random.default_rng(seed).permutation(len(evaluable))
    n_test = int(round(len(evaluable) * test_frac))
    test = sorted(evaluable[i] for i in order[:n_test])
    train = sorted([evaluable[i] for i in order[n_test:]] + rare)
    return {"train": train, "test": test}


def split_val(
    train_ids: list[str], val_frac: float, seed: int
) -> tuple[list[str], list[str]]:
    """Carve a validation set of dogs out of the training dogs (for model selection)."""
    ids = sorted(train_ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    n_val = max(1, int(round(len(ids) * val_frac)))
    val = sorted(ids[i] for i in order[:n_val])
    train = sorted(ids[i] for i in order[n_val:])
    return train, val


def petfinder_split(
    labels: list[str], test_ids: list[str], val_frac: float, seed: int
) -> dict[str, list[str]]:
    """Identity-disjoint train / val / test over PetFinder dogs.

    `test_ids` is fixed by the caller (the 1,000-dog sample every earlier result was scored on,
    so numbers stay comparable). The remaining dogs are split into train and a validation set
    used for model selection.
    """
    all_ids = sorted(set(labels))
    test = sorted(set(test_ids) & set(all_ids))
    rest = [d for d in all_ids if d not in set(test)]
    train, val = split_val(rest, val_frac, seed)
    return {"train": train, "val": val, "test": test}


def petfinder_main() -> None:
    from petmatch.evalsets import load_eval_sets

    params = load_params()
    p = paths(params)
    index = json.loads((p["processed"] / "petfinder_index.json").read_text())
    _, test_labels = load_eval_sets(params, names=["petfinder"])["petfinder"]
    split = petfinder_split(
        index["labels"],
        sorted(set(test_labels)),
        params["train"]["val_frac"],
        params["split"]["seed"],
    )
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(split[a]) & set(split[b]), f"identity leakage between {a} and {b}"
    (p["processed"] / "petfinder_split.json").write_text(json.dumps(split))
    print({k: len(v) for k, v in split.items()})


def main() -> None:
    params = load_params()
    p = paths(params)
    _, labels = list_images(p["interim"])
    s = params["split"]
    split = split_identities(labels, s["test_frac"], s["seed"], s["min_images"])
    assert not set(split["train"]) & set(split["test"]), "identity leakage between splits"
    p["processed"].mkdir(parents=True, exist_ok=True)
    Path(p["processed"] / "split.json").write_text(json.dumps(split))
    print(f"train dogs: {len(split['train'])}  test dogs: {len(split['test'])}")


if __name__ == "__main__":
    if sys.argv[1:] == ["petfinder"]:
        petfinder_main()
    elif not sys.argv[1:]:
        main()
    else:
        sys.exit("usage: python -m petmatch.splits [petfinder]")
