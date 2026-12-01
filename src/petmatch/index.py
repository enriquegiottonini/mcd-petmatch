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

TARGET_ID = "your target"  # label of the uploaded target photo in compare results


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

    def rank_with_target(self, query: np.ndarray, target: np.ndarray, k: int = 5) -> dict:
        """Rank every dog for `query` after adding `target` as one more dog (this call only;
        the index itself is not changed). Returns the top-k, whether the target made it into
        them, and the target's rank among all candidates."""
        q = l2_normalize(np.atleast_2d(query).astype(np.float32))[0]
        t = l2_normalize(np.atleast_2d(target).astype(np.float32))[0]
        best: dict[str, tuple[float, str]] = {}
        scores = self.embeddings @ q
        for dog, score, source in zip(self.dog_ids, scores, self.sources, strict=True):
            if dog not in best or score > best[dog][0]:
                best[dog] = (float(score), source)
        entries = [
            {"dog_id": d, "score": s, "source": src, "is_target": False}
            for d, (s, src) in best.items()
        ]
        entries.append(
            {"dog_id": TARGET_ID, "score": float(t @ q), "source": None, "is_target": True}
        )
        entries.sort(key=lambda e: -e["score"])
        for rank, entry in enumerate(entries, start=1):
            entry["rank"] = rank
        target = next(e for e in entries if e["is_target"])
        return {
            "matches": entries[:k],
            "found": target["rank"] <= k,
            "target_rank": target["rank"],
            "target_score": target["score"],
            "candidates": len(entries),
        }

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


def split_probes(
    sources: list[str], labels: list[str], probes_per_dog: int
) -> tuple[list[int], list[int]]:
    """Indices of (gallery, probe) photos. Per dog the last `probes_per_dog` photos by path
    are probes: queries a lost-dog owner could upload, which are NOT in the gallery."""
    by_dog: dict[str, list[int]] = {}
    for i in sorted(range(len(sources)), key=lambda i: sources[i]):
        by_dog.setdefault(labels[i], []).append(i)
    gallery, probes = [], []
    for idxs in by_dog.values():
        n_probe = min(probes_per_dog, len(idxs) - 1)  # always leave >= 1 photo in the gallery
        gallery += idxs[: len(idxs) - n_probe]
        probes += idxs[len(idxs) - n_probe :]
    return sorted(gallery), sorted(probes)


def reference_scores(embeddings: np.ndarray) -> np.ndarray:
    """Top-1 cosine similarity of each gallery photo to its nearest *other* photo. This is
    the healthy-system score distribution that live query scores are compared against."""
    e = l2_normalize(embeddings.astype(np.float64))
    sim = e @ e.T
    np.fill_diagonal(sim, -np.inf)
    return sim.max(axis=1).astype(np.float32)


def build() -> None:
    """Build the serving gallery (test dogs, minus probe photos) and its monitoring reference."""
    import json

    params = load_params()
    p = paths(params)
    z = np.load(p["artifacts"] / "embeddings.npz", allow_pickle=False)
    split = json.loads((p["processed"] / "split.json").read_text())
    keep = np.flatnonzero(np.isin(z["labels"], split["test"]))
    emb, labels, sources = z["embeddings"][keep], z["labels"][keep], z["paths"][keep]

    gal, probe = split_probes(list(sources), list(labels), params["index"]["probes_per_dog"])
    idx = GalleryIndex(dim=emb.shape[1], model_name=str(z["model_name"]))
    idx.add(emb[gal], list(labels[gal]), list(sources[gal]))
    idx.save(p["artifacts"] / "gallery.npz")
    np.save(p["artifacts"] / "reference_scores.npy", reference_scores(emb[gal]))
    (p["artifacts"] / "probes.json").write_text(
        json.dumps({"paths": list(sources[probe]), "labels": list(labels[probe])})
    )
    print(
        f"gallery: {len(idx)} photos of {len(set(idx.dog_ids))} dogs; "
        f"{len(probe)} probe photos held out"
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        sys.exit("usage: python -m petmatch.index build")
    build()
