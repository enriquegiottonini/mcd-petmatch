"""Publish the trained model in models/, so the repo and the Docker image can serve it
without training anything:  python -m petmatch.release   (or `make release`)

models/ gets the checkpoint, the gallery index, the monitoring reference, a few example
photos to try the API with, and provenance.json. Nothing is copied unless the files are
consistent with each other and with the evaluated metrics, and the quality gate passes, so a
stale or half-updated release cannot be published by accident.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import numpy as np

from petmatch import gate
from petmatch.artifacts import file_digest
from petmatch.config import ROOT, load_params

N_EXAMPLES = 6
DATA_DIR = "data/interim/dogfacenet"  # where the gallery photos' relative paths point


def problems(root: Path, params: dict) -> list[str]:
    """Everything that makes the current artifacts unfit for release (empty = fit)."""
    ckpt, gallery = root / "artifacts/model.pt", root / "artifacts/gallery.npz"
    found = [f"missing {p}" for p in (ckpt, gallery, root / "artifacts/reference_scores.npy")
             if not p.exists()]
    if found:
        return found
    gallery_model = str(np.load(gallery, allow_pickle=False)["model_name"])
    expected = f"{gallery_model.split('@')[0]}@{file_digest(ckpt)}"
    metrics = json.loads((root / "reports/metrics.json").read_text())
    pretrained = json.loads((root / "reports/metrics_pretrained.json").read_text())
    if gallery_model != expected:
        found.append(f"gallery was built for {gallery_model!r}, checkpoint is {expected!r}")
    sources = np.load(gallery, allow_pickle=False)["sources"]
    absent = [str(x) for x in sources if not (root / DATA_DIR / str(x)).is_file()]
    if absent:
        found.append(
            f"{len(absent)} gallery photos are missing from {DATA_DIR} (run the extract stage)"
        )
    if metrics["model"] != expected:
        found.append(f"metrics are for {metrics['model']!r}, checkpoint is {expected!r}")
    return found + gate.check(metrics, pretrained, params["gate"])


def copy_examples(root: Path, out: Path, n: int, seed: int) -> list[str]:
    """A few held-out probe photos (not in the gallery) to try the API with."""
    probes = json.loads((root / "artifacts/probes.json").read_text())
    pick = np.random.default_rng(seed).choice(len(probes["paths"]), size=n, replace=False)
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for i in sorted(pick):
        name = f"dog_{probes['labels'][i]}.jpg"
        shutil.copyfile(root / "data/interim/dogfacenet" / probes["paths"][i], out / name)
        names.append(name)
    return names


def copy_gallery_images(root: Path, out: Path) -> int:
    """Copy every gallery photo, keeping its relative path, so the app can show matches."""
    sources = sorted({str(x) for x in np.load(out / "gallery.npz", allow_pickle=False)["sources"]})
    for source in sources:
        dest = out / "gallery_images" / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / DATA_DIR / source, dest)
    return len(sources)


def trained_on(params: dict) -> list[dict]:
    """The datasets the checkpoint was trained on, with their licences."""
    datasets = [{
        "dataset": "DogFaceNet (Mougeot et al.), identity-disjoint split",
        "license": "CC-BY-4.0",
        "source": "https://zenodo.org/records/12578449",
    }]
    mode = params["train"].get("petfinder", "none")
    if mode != "none":
        datasets.append({
            "dataset": "PetFinder.my Adoption Prediction (Kaggle), single-dog listings, "
                       "identity-disjoint train / validation / test split",
            "license": "Kaggle competition data, used under its rules (checked by the author)",
            "source": "https://www.kaggle.com/competitions/petfinder-adoption-prediction",
            "photos": {"head": "cropped to the dog's head", "full": "whole photos"}.get(mode, mode),
            "note": "The 1,000 test dogs were never used for training or model selection.",
        })
    return datasets


def preprocessing(params: dict) -> dict:
    """What every query photo goes through before the model sees it."""
    if params["train"].get("petfinder", "none") != "head":
        return {"crop": None}
    c = params["crop"]
    return {"crop": {
        "detector": c["model"], "detector_license": "Apache-2.0",
        "prompt": c["prompts"]["head"], "margin": c["margin"], "threshold": c["threshold"],
        "if_nothing_found": "the whole photo is used",
    }}


def git_commit(root: Path) -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
        return sha + (" (uncommitted changes)" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def release(root: Path, params: dict) -> Path:
    found = problems(root, params)
    if found:
        raise SystemExit("release refused:\n  " + "\n  ".join(found))

    out = root / "models"
    out.mkdir(exist_ok=True)
    for name in ("model.pt", "gallery.npz", "reference_scores.npy"):
        shutil.copyfile(root / "artifacts" / name, out / name)
    examples = copy_examples(root, out / "examples", N_EXAMPLES, params["eval"]["seed"])
    n_images = copy_gallery_images(root, out)

    metrics = json.loads((root / "reports/metrics.json").read_text())
    clean = {s: c["clean"] for s, c in metrics["sets"].items()}
    gallery = np.load(out / "gallery.npz", allow_pickle=False)
    provenance = {
        "model_id": metrics["model"],
        "released": date.today().isoformat(),
        "code_commit": git_commit(root),
        "base_model": {"name": params["model"]["name"], "license": "Apache-2.0"},
        "fine_tuning": params["train"],
        "trained_on": trained_on(params),
        "preprocessing": preprocessing(params),
        "gallery": {
            "photos": len(gallery["dog_ids"]),
            "dogs": len(set(gallery["dog_ids"].tolist())),
            "content": "held-out DogFaceNet test dogs; probe photos are excluded",
        },
        "clean_metrics": {
            s: {k: round(v, 4) for k, v in c.items() if k != "n_queries"}
            for s, c in clean.items()
        },
        "gallery_images": {
            "count": n_images,
            "license": "CC-BY-4.0",
            "source": "https://zenodo.org/records/12578449",
            "note": "DogFaceNet photos of the gallery dogs, shown in the web app's results.",
        },
        "examples": examples,
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return out


def main() -> None:
    out = release(ROOT, load_params())
    print(f"released {json.loads((out / 'provenance.json').read_text())['model_id']} -> {out}")


if __name__ == "__main__":
    main()
