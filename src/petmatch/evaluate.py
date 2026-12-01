"""Open-set retrieval evaluation on held-out dogs, clean and under perturbations.

Protocol: every test photo is a query against all *other* test photos (leave-one-out).
For a perturbed run the query is the perturbed photo and the gallery stays clean, which is
the realistic case: a blurry night photo of a lost dog vs. clean photos on file.

Run as:  python -m petmatch.evaluate
"""

from __future__ import annotations

import json

import numpy as np
from PIL import Image

from petmatch import perturb
from petmatch.config import load_params, paths
from petmatch.embed import Embedder, HFEmbedder
from petmatch.metrics import retrieval_metrics


def evaluate(
    embedder: Embedder,
    clean_emb: np.ndarray,
    labels: np.ndarray,
    image_files: list,
    perturbations: list[str],
    ks: tuple[int, ...],
) -> dict[str, dict]:
    results = {
        "clean": retrieval_metrics(clean_emb, labels, clean_emb, labels, ks, exclude_self=True)
    }
    for name in perturbations:
        imgs = [perturb.apply(name, Image.open(f), seed=i) for i, f in enumerate(image_files)]
        q = embedder.embed(imgs)
        results[name] = retrieval_metrics(q, labels, clean_emb, labels, ks, exclude_self=True)
    return results


def main() -> None:
    params = load_params()
    p = paths(params)
    m, e = params["model"], params["eval"]

    z = np.load(p["artifacts"] / "embeddings.npz", allow_pickle=False)
    if str(z["model_name"]) != m["name"]:
        raise SystemExit("embeddings.npz was built with a different model; rerun the embed stage")
    split = json.loads((p["processed"] / "split.json").read_text())
    keep = np.isin(z["labels"], split["test"])

    embedder = HFEmbedder(m["name"], m["batch_size"], m["device"])
    results = evaluate(
        embedder,
        z["embeddings"][keep],
        z["labels"][keep],
        [p["interim"] / x for x in z["paths"][keep]],
        e["perturbations"],
        tuple(e["ks"]),
    )

    p["reports"].mkdir(parents=True, exist_ok=True)
    (p["reports"] / "metrics.json").write_text(json.dumps(results, indent=2))
    for cond, r in results.items():
        print(f"{cond:>10}: " + "  ".join(f"{k}={v:.3f}" for k, v in r.items() if k != "n_queries"))

    try:  # experiment tracking is optional locally, always on in compose
        import mlflow

        with mlflow.start_run(run_name=f"eval-{m['name']}"):
            mlflow.log_params({"model": m["name"], **params["split"]})
            for cond, r in results.items():
                mlflow.log_metrics({f"{cond}/{k}": v for k, v in r.items()})
    except ImportError:
        pass


if __name__ == "__main__":
    main()
