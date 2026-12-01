"""Open-set retrieval evaluation on named eval sets, clean and under perturbations.

Protocol: every photo is a query against all *other* photos of the set (leave-one-out).
For a perturbed run the query is the perturbed photo and the gallery stays clean, which is
the realistic case: a blurry night photo of a lost dog vs. clean photos on file.

Run as:  python -m petmatch.evaluate [--model NAME] [--out reports/metrics.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from petmatch import perturb
from petmatch.config import ROOT, load_params
from petmatch.embed import Embedder, embed_paths, make_embedder
from petmatch.evalsets import load_eval_sets
from petmatch.metrics import retrieval_metrics


def evaluate_set(
    embedder: Embedder,
    files: list[Path],
    labels: np.ndarray,
    perturbations: list[str],
    ks: tuple[int, ...],
) -> dict[str, dict]:
    clean = embed_paths(embedder, files)
    results = {"clean": retrieval_metrics(clean, labels, clean, labels, ks, exclude_self=True)}
    for name in perturbations:
        q = embed_paths(embedder, files, transform=lambda img, i, n=name: perturb.apply(n, img, i))
        results[name] = retrieval_metrics(q, labels, clean, labels, ks, exclude_self=True)
    return results


def _mlflow_key(set_name: str, cond: str, metric: str) -> str:
    # MLflow metric names cannot contain "@"
    return f"{set_name}/{cond}/{metric.replace('@', '_at_')}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="override model.name from params.yaml (e.g. color-hist)")
    ap.add_argument("--checkpoint", help="checkpoint path, or 'none' for the pretrained model")
    ap.add_argument("--out", default="reports/metrics.json")
    ap.add_argument("--sets-key", default="sets", help="sets (eval.sets) | crop_sets (crop.sets)")
    ap.add_argument("--only", nargs="+", help="evaluate just these named sets")
    ap.add_argument("--clean-only", action="store_true", help="skip the perturbation conditions")
    args = ap.parse_args()

    params = load_params()
    if args.model:
        params["model"]["name"] = args.model
    if args.checkpoint:
        params["model"]["checkpoint"] = None if args.checkpoint == "none" else args.checkpoint
    e = params["eval"]

    embedder = make_embedder(params["model"])
    results = {"model": embedder.name, "sets": {}}
    perturbations = [] if args.clean_only else e["perturbations"]
    eval_sets = load_eval_sets(params, names=args.only, key=args.sets_key)
    for set_name, (files, labels) in eval_sets.items():
        print(f"[{set_name}] {len(files)} photos, {len(set(labels))} dogs")
        results["sets"][set_name] = evaluate_set(
            embedder, files, labels, perturbations, tuple(e["ks"])
        )
        for cond, r in results["sets"][set_name].items():
            line = "  ".join(f"{k}={v:.3f}" for k, v in r.items() if k != "n_queries")
            print(f"  {cond:>10}: {line}")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))

    try:  # experiment tracking is optional locally, always on in compose
        import mlflow

        with mlflow.start_run(run_name=f"eval-{results['model']}"):
            mlflow.log_params({"model": results["model"], **params["split"]})
            for set_name, conds in results["sets"].items():
                for cond, r in conds.items():
                    mlflow.log_metrics({_mlflow_key(set_name, cond, k): v for k, v in r.items()})
    except ImportError:
        pass


if __name__ == "__main__":
    main()
