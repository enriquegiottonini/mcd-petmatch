"""Live demo and deployment evidence: query a RUNNING API with held-out photos of known dogs,
each also degraded (dim light, noise, blur, ...), and report how often the right dog is found.

    python scripts/demo.py --url http://localhost:8000 --n-dogs 100

Probe photos are held out of the gallery by `petmatch.index`, so this mimics a lost-dog photo
of a dog the system has other photos of. Needs `pip install httpx` (in the dev extra).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from petmatch import perturb  # noqa: E402
from petmatch.config import ROOT, load_params, paths  # noqa: E402


def search(client: httpx.Client, url: str, img: Image.Image, k: int) -> list[str]:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    r = client.post(
        f"{url}/search", files={"file": ("q.jpg", buf.getvalue(), "image/jpeg")}, data={"k": k}
    )
    r.raise_for_status()
    return [m["dog_id"] for m in r.json()["matches"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n-dogs", type=int, default=100)
    ap.add_argument("--out", default="reports/demo.json")
    args = ap.parse_args()

    params = load_params()
    p = paths(params)
    probes = json.loads((p["artifacts"] / "probes.json").read_text())
    rng = np.random.default_rng(params["eval"]["seed"])
    n_probes = len(probes["paths"])
    pick = rng.choice(n_probes, size=min(args.n_dogs, n_probes), replace=False)
    conditions = ["clean", *params["eval"]["perturbations"]]
    hits = {c: {1: 0, 5: 0} for c in conditions}

    with httpx.Client(timeout=60) as client:
        health = client.get(f"{args.url}/health").json()
        print(f"API: model={health['model']} gallery={health['gallery_dogs']} dogs")
        for n, i in enumerate(pick):
            true_dog = probes["labels"][i]
            img = Image.open(p["interim"] / probes["paths"][i]).convert("RGB")
            for cond in conditions:
                q = img if cond == "clean" else perturb.apply(cond, img, seed=int(i))
                ranked = search(client, args.url, q, k=5)
                hits[cond][1] += ranked[:1] == [true_dog]
                hits[cond][5] += true_dog in ranked
            if (n + 1) % 25 == 0:
                print(f"  {n + 1}/{len(pick)} dogs queried", flush=True)

    total = len(pick)
    table = {c: {"recall@1": h[1] / total, "recall@5": h[5] / total} for c, h in hits.items()}
    print(f"\nrecall over {total} probe photos (gallery excludes the probes)")
    for c, r in table.items():
        print(f"  {c:>10}: R@1 {r['recall@1']:.2f}  R@5 {r['recall@5']:.2f}")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"model": health["model"], "n_queries": total, "recall": table}
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
