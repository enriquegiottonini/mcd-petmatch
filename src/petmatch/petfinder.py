"""Turn the PetFinder.my Kaggle zip into dog identity groups (same layout idea as DogFaceNet).

The zip needs a Kaggle account, so it is placed in data/raw/ by hand. Each listing (PetID) has
several photos of one animal, which gives identity labels for free. We keep dogs that are
listed alone (Quantity == 1; multi-animal listings mix identities) and have enough photos.

Run as:  python -m petmatch.petfinder
"""

from __future__ import annotations

import csv
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

from petmatch.config import load_params, paths

CSV_MEMBER = "train/train.csv"
IMAGE_DIR = "train_images/"
DOG = "1"  # PetFinder "Type": 1 = dog, 2 = cat


def select_groups(rows: list[dict], files: list[str], min_photos: int = 2) -> dict[str, list[str]]:
    """Map PetID -> its photo filenames, for single-dog listings with >= min_photos photos."""
    by_pet: dict[str, list[str]] = defaultdict(list)
    for f in files:
        by_pet[f.rsplit("-", 1)[0]].append(f)
    wanted = {r["PetID"] for r in rows if r["Type"] == DOG and r["Quantity"] == "1"}
    return {
        pid: sorted(fs)
        for pid, fs in by_pet.items()
        if pid in wanted and len(fs) >= min_photos
    }


def _is_safe(name: str) -> bool:
    return not name.startswith("/") and ".." not in Path(name).parts


def extract_train(zip_path: Path, out_dir: Path) -> None:
    """Extract only the train CSV and train images; skip files already present."""
    if not zip_path.exists():
        raise SystemExit(
            f"PetFinder zip not found: {zip_path}\n"
            "Download 'petfinder-adoption-prediction.zip' from Kaggle (accept the competition "
            "rules first) and place it in data/raw/."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            if not (info.filename == CSV_MEMBER or info.filename.startswith(IMAGE_DIR)):
                continue
            if not _is_safe(info.filename):
                raise ValueError(f"unsafe path in zip: {info.filename}")
            target = out_dir / info.filename
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            z.extract(info, out_dir)


def build_index(root: Path, min_photos: int) -> dict[str, list[str]]:
    with open(root / CSV_MEMBER, newline="") as f:
        rows = list(csv.DictReader(f))
    files = sorted(p.name for p in (root / IMAGE_DIR).iterdir() if p.suffix.lower() == ".jpg")
    groups = select_groups(rows, files, min_photos)
    return {
        "paths": [f"{IMAGE_DIR}{fn}" for fs in groups.values() for fn in fs],
        "labels": [pid for pid, fs in groups.items() for _ in fs],
    }


def main() -> None:
    params = load_params()
    p = paths(params)
    extract_train(p["petfinder_zip"], p["petfinder"])
    index = build_index(p["petfinder"], params["petfinder"]["min_photos"])
    p["processed"].mkdir(parents=True, exist_ok=True)
    (p["processed"] / "petfinder_index.json").write_text(json.dumps(index))
    print(f"petfinder: {len(index['paths'])} photos of {len(set(index['labels']))} dogs")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit("usage: python -m petmatch.petfinder")
    main()
