"""Data validation gate: fail loudly before training or evaluating on bad data.

Run as:  python -m petmatch.validate     (writes reports/validation.json, exits 1 on failure)
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

from petmatch.config import load_params, paths
from petmatch.data import list_images


def unreadable_images(files: list[Path]) -> list[str]:
    bad = []
    for f in files:
        try:
            with Image.open(f) as im:
                im.verify()
        except Exception:
            bad.append(str(f))
    return bad


def duplicates_across_splits(
    files: list[Path], labels: list[str], train_ids: set[str], test_ids: set[str]
) -> int:
    """Count distinct images (by content hash) that appear under both a train and a test dog."""
    seen: dict[str, set[str]] = {}
    for f, lab in zip(files, labels, strict=True):
        side = "train" if lab in train_ids else "test" if lab in test_ids else None
        if side:
            seen.setdefault(hashlib.md5(f.read_bytes()).hexdigest(), set()).add(side)
    return sum(len(sides) == 2 for sides in seen.values())


def validate(params: dict) -> dict:
    p = paths(params)
    min_images = params["split"]["min_images"]
    min_photos = params["petfinder"]["min_photos"]

    files, labels = list_images(p["interim"])
    split = json.loads((p["processed"] / "split.json").read_text())
    train_ids, test_ids = set(split["train"]), set(split["test"])
    per_dog = Counter(labels)
    pf = json.loads((p["processed"] / "petfinder_index.json").read_text())
    pf_files = [p["petfinder"] / x for x in pf["paths"]]
    pf_counts = Counter(pf["labels"])

    checks = {
        "dogfacenet_unreadable_images": len(unreadable_images(files)),
        "dogfacenet_dogs_below_min_images": sum(c < min_images for c in per_dog.values()),
        "split_identity_overlap": len(train_ids & test_ids),
        "split_unassigned_dogs": len(set(per_dog) - train_ids - test_ids),
        "duplicate_images_across_split": duplicates_across_splits(
            files, labels, train_ids, test_ids
        ),
        "petfinder_missing_files": sum(not f.exists() for f in pf_files),
        "petfinder_unreadable_images": len(unreadable_images([f for f in pf_files if f.exists()])),
        "petfinder_dogs_below_min_photos": sum(c < min_photos for c in pf_counts.values()),
    }
    # Every check counts a problem, so zero is required.
    return {"passed": all(v == 0 for v in checks.values()), **checks}


def main() -> None:
    params = load_params()
    report = validate(params)
    out = paths(params)["reports"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
