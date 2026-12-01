"""End-to-end robustness: degrade the RAW photo, then detect, crop and embed it, as the app does.

The standard robustness table (petmatch.evaluate) perturbs photos AFTER they were cropped, so it
cannot see the detector failing on a dim, noisy or blurry photo. Here the whole chain runs on the
degraded photo. Detection is slow, so this uses a sample of the PetFinder test dogs.

    python -m petmatch.e2e [--dogs 60] [--out reports/e2e_robustness.json]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from PIL import Image

from petmatch import perturb
from petmatch.config import ROOT, load_params
from petmatch.cropper import Cropper
from petmatch.embed import Embedder, embed_paths
from petmatch.evaluate import evaluate_set
from petmatch.metrics import retrieval_metrics


def evaluate_e2e(
    embedder: Embedder,
    cropper: Cropper,
    raw_files: list,
    gallery_files: list,
    labels: np.ndarray,
    perturbations: list[str],
    ks: tuple[int, ...] = (1, 5),
    batch: int = 64,
) -> dict[str, dict]:
    """Per condition: retrieval metrics of the full chain, how often a head was found, and, for
    comparison, the metrics when the same perturbation is applied after cropping."""
    gallery = embed_paths(embedder, gallery_files)
    post_crop = evaluate_set(embedder, gallery_files, labels, perturbations, ks)
    results = {}
    for cond in ["clean", *perturbations]:
        queries, found = [], 0
        for i, f in enumerate(raw_files):
            img = Image.open(f).convert("RGB")
            if cond != "clean":
                img = perturb.apply(cond, img, seed=i)
            cropped, info = cropper.crop(img)
            queries.append(cropped)
            found += bool(info["found"])
        chunks = [embedder.embed(queries[j : j + batch]) for j in range(0, len(queries), batch)]
        q = np.concatenate(chunks)
        m = retrieval_metrics(q, labels, gallery, labels, ks, exclude_self=True)
        results[cond] = {
            "end_to_end": {k: round(v, 4) for k, v in m.items() if k != "n_queries"},
            "perturbed_after_crop": {
                k: round(v, 4) for k, v in post_crop[cond if cond != "clean" else "clean"].items()
                if k != "n_queries"
            },
            "head_found_rate": round(found / len(raw_files), 4),
        }
    return results


def main() -> None:
    from petmatch.cropper import build_head_cropper
    from petmatch.embed import make_embedder
    from petmatch.evalsets import load_eval_sets, subsample_dogs

    ap = argparse.ArgumentParser()
    ap.add_argument("--dogs", type=int, default=60)
    ap.add_argument("--out", default="reports/e2e_robustness.json")
    args = ap.parse_args()

    params = load_params()
    full, labels = load_eval_sets(params, names=["petfinder"])["petfinder"]
    crops, _ = load_eval_sets(params, names=["petfinder_head"])["petfinder_head"]
    by_full = dict(zip(full, crops, strict=True))
    raw_files, labels = subsample_dogs(full, labels, args.dogs, params["eval"]["seed"])
    gallery_files = [by_full[f] for f in raw_files]
    print(f"{len(raw_files)} photos of {len(set(labels))} PetFinder test dogs", flush=True)

    results = evaluate_e2e(
        make_embedder(params["model"]), build_head_cropper(params), raw_files, gallery_files,
        labels, params["eval"]["perturbations"],
    )
    for cond, r in results.items():
        e, p = r["end_to_end"], r["perturbed_after_crop"]
        print(f"{cond:>10}: end-to-end R@1 {e['recall@1']:.3f} | perturbed after crop "
              f"R@1 {p['recall@1']:.3f} | head found {r['head_found_rate']:.0%}")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n_photos": len(raw_files), "n_dogs": len(set(labels)),
                               "conditions": results}, indent=2))


if __name__ == "__main__":
    main()
