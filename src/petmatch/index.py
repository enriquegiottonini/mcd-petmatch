"""A small cosine-similarity gallery index.

Brute-force numpy is plenty for thousands of dogs. If the gallery grows past ~100k photos,
swap this class for FAISS behind the same interface.

The index is only valid for the embedding model that produced it, so `model_name` is stored
alongside the vectors and checked on load: changing the model means re-embedding the gallery.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from petmatch.config import load_params, paths
from petmatch.metrics import l2_normalize


class GalleryIndex:
    def __init__(self, dim: int, model_name: str):
        self.dim = dim
        self.model_name = model_name
        self.embeddings = np.zeros((0, dim), dtype=np.float32)
        self.dog_ids: list[str] = []
        self.sources: list[str] = []

    def __len__(self) -> int:
        return len(self.dog_ids)

    def add(self, embeddings: np.ndarray, dog_ids: list[str], sources: list[str] | None = None):
        embeddings = l2_normalize(np.atleast_2d(embeddings).astype(np.float32))
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {embeddings.shape[1]}")
        if len(dog_ids) != len(embeddings):
            raise ValueError("dog_ids and embeddings must have the same length")
        self.embeddings = np.vstack([self.embeddings, embeddings])
        self.dog_ids += list(dog_ids)
        self.sources += list(sources) if sources else [""] * len(dog_ids)

    def search(self, query: np.ndarray, k: int = 5) -> list[dict]:
        """Top-k *dogs* (best photo per dog), highest cosine similarity first."""
        if len(self) == 0:
            return []
        q = l2_normalize(np.atleast_2d(query).astype(np.float32))[0]
        scores = self.embeddings @ q
        best: dict[str, tuple[float, str]] = {}
        for i in np.argsort(-scores):
            dog = self.dog_ids[i]
            if dog not in best:
                best[dog] = (float(scores[i]), self.sources[i])
            if len(best) == k:
                break
        return [{"dog_id": d, "score": s, "source": src} for d, (s, src) in best.items()]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            embeddings=self.embeddings,
            dog_ids=np.array(self.dog_ids),
            sources=np.array(self.sources),
            model_name=np.array(self.model_name),
        )

    @classmethod
    def load(cls, path: Path, expected_model: str | None = None) -> GalleryIndex:
        z = np.load(path, allow_pickle=False)
        model_name = str(z["model_name"])
        if expected_model is not None and model_name != expected_model:
            raise ValueError(
                f"index was built with {model_name!r} but the service uses {expected_model!r}; "
                "rebuild the index with the new model"
            )
        idx = cls(dim=z["embeddings"].shape[1], model_name=model_name)
        idx.embeddings = z["embeddings"].astype(np.float32)
        idx.dog_ids = [str(x) for x in z["dog_ids"]]
        idx.sources = [str(x) for x in z["sources"]]
        return idx


def build() -> None:
    """Build the serving gallery from the test dogs' clean embeddings."""
    import json

    params = load_params()
    p = paths(params)
    z = np.load(p["artifacts"] / "embeddings.npz", allow_pickle=False)
    split = json.loads((p["processed"] / "split.json").read_text())
    keep = np.isin(z["labels"], split["test"])
    idx = GalleryIndex(dim=z["embeddings"].shape[1], model_name=str(z["model_name"]))
    idx.add(z["embeddings"][keep], list(z["labels"][keep]), list(z["paths"][keep]))
    idx.save(p["artifacts"] / "gallery.npz")
    print(f"gallery: {len(idx)} photos of {len(set(idx.dog_ids))} dogs")


if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        sys.exit("usage: python -m petmatch.index build")
    build()
