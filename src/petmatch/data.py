"""Fetch, unpack and inspect the DogFaceNet dataset (Zenodo record 12578449, CC-BY-4.0).

Run as:  python -m petmatch.data {download|extract|report}
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from petmatch.config import load_params, paths

ZENODO_URL = "https://zenodo.org/records/12578449/files/{name}?download=1"

# md5 checksums as published by the Zenodo API.
FILES = {
    "DogFaceNet_224resized.zip": "010c207e202bb499039452aa7363b015",  # ~75.6 MB
    "classes_train.txt": "67f7bc3aecb967e43aa2585a1a4879d6",
    "classes_test.txt": "0afc77355916e658a00b050979534ad7",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest_dir: Path, files: dict[str, str] = FILES) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in files.items():
        dest = dest_dir / name
        if dest.exists() and md5sum(dest) == expected:
            print(f"ok (cached): {name}")
            continue
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(ZENODO_URL.format(name=name), dest)
        got = md5sum(dest)
        if got != expected:
            dest.unlink()
            raise RuntimeError(f"checksum mismatch for {name}: {got} != {expected}")
        print(f"ok: {name}")


def extract(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)


def list_images(root: Path) -> tuple[list[Path], list[str]]:
    """Return (image paths, identity labels). The label is the parent folder name,
    which works regardless of how deeply the zip nests the identity folders."""
    paths_ = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    return paths_, [p.parent.name for p in paths_]


def dataset_report(labels: list[str]) -> dict:
    """Summarise how many photos each dog has. This decides whether re-ID is feasible."""
    counts = Counter(labels)
    per_dog = sorted(counts.values())
    n = len(per_dog)
    return {
        "n_images": len(labels),
        "n_dogs": n,
        "dogs_with_1_image": sum(c == 1 for c in per_dog),
        "dogs_with_2plus": sum(c >= 2 for c in per_dog),
        "dogs_with_3plus": sum(c >= 3 for c in per_dog),
        "dogs_with_5plus": sum(c >= 5 for c in per_dog),
        "images_per_dog_min": per_dog[0] if n else 0,
        "images_per_dog_median": per_dog[n // 2] if n else 0,
        "images_per_dog_max": per_dog[-1] if n else 0,
    }


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    params = load_params()
    p = paths(params)
    if cmd == "download":
        download(p["raw"])
    elif cmd == "extract":
        extract(p["raw"] / "DogFaceNet_224resized.zip", p["interim"])
    elif cmd == "report":
        _, labels = list_images(p["interim"])
        report = dataset_report(labels)
        p["reports"].mkdir(parents=True, exist_ok=True)
        (p["reports"] / "dataset_report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    else:
        sys.exit("usage: python -m petmatch.data {download|extract|report}")


if __name__ == "__main__":
    main(sys.argv[1:])
