"""Compare models on the PetFinder test dogs with confidence intervals (bootstrap over dogs).

    uv run python scripts/compare_models.py        # writes reports/model_comparison.json

Photos of the same dog are not independent, so the bootstrap resamples whole dogs, not photos.
Checkpoints compared (none of them saw the 1,000 test dogs):
  - artifacts/model_dfn_only.pt : fine-tuned on DogFaceNet only (git show 56e2f53:models/model.pt)
  - artifacts/model_pf_full.pt  : + PetFinder, whole photos (petmatch.train --petfinder full)
  - artifacts/model.pt          : + PetFinder, head crops      (the published model, dvc repro)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from petmatch.config import ROOT, load_params  # noqa: E402
from petmatch.embed import HFEmbedder, embed_paths  # noqa: E402
from petmatch.evalsets import load_eval_sets  # noqa: E402
from petmatch.metrics import l2_normalize  # noqa: E402

N_BOOT, SEED = 2000, 0


def top1_hits(checkpoint: Path, files: list, labels: np.ndarray) -> np.ndarray:
    """1.0 where a photo's nearest other photo shows the same dog, else 0.0 (leave-one-out)."""
    embedder = HFEmbedder("facebook/dinov2-small", 32, "auto", checkpoint)
    x = l2_normalize(embed_paths(embedder, files).astype(np.float64))
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    return (labels[sim.argmax(axis=1)] == labels).astype(float)


def main() -> None:
    params = load_params()
    full, labels = load_eval_sets(params, names=["petfinder"])["petfinder"]
    crops, _ = load_eval_sets(params, names=["petfinder_head"], key="sets")["petfinder_head"]
    labels = np.asarray(labels)
    art = ROOT / params["data"]["artifacts_dir"]
    models = {
        "dfn_only_full_photos": top1_hits(art / "model_dfn_only.pt", full, labels),
        "petfinder_full_photos": top1_hits(art / "model_pf_full.pt", full, labels),
        "petfinder_head_crops": top1_hits(art / "model.pt", crops, labels),
    }

    dogs = np.unique(labels)
    rows = {d: np.flatnonzero(labels == d) for d in dogs}
    rng = np.random.default_rng(SEED)
    samples = [
        np.concatenate([rows[d] for d in rng.choice(dogs, len(dogs))]) for _ in range(N_BOOT)
    ]

    def diff(a: str, b: str) -> dict:
        boots = [models[a][s].mean() - models[b][s].mean() for s in samples]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"difference": round(float(models[a].mean() - models[b].mean()), 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)]}

    report = {
        "test_set": f"PetFinder test dogs: {len(labels)} photos of {len(dogs)} dogs",
        "bootstrap": f"{N_BOOT} resamples of whole dogs, seed {SEED}",
        "recall_at_1": {k: round(float(v.mean()), 4) for k, v in models.items()},
        "petfinder_full_minus_dfn_only": diff("petfinder_full_photos", "dfn_only_full_photos"),
        "petfinder_head_minus_dfn_only": diff("petfinder_head_crops", "dfn_only_full_photos"),
        "petfinder_full_minus_petfinder_head": diff(
            "petfinder_full_photos", "petfinder_head_crops"
        ),
    }
    out = ROOT / params["data"]["reports_dir"] / "model_comparison.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
