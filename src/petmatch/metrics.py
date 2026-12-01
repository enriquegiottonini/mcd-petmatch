"""Retrieval metrics: Recall@k and mean Average Precision."""

from __future__ import annotations

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def retrieval_metrics(
    query_emb: np.ndarray,
    query_labels: np.ndarray,
    gallery_emb: np.ndarray,
    gallery_labels: np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10),
    exclude_self: bool = False,
) -> dict[str, float]:
    """Rank the gallery for each query by cosine similarity.

    With `exclude_self=True` query i *is* gallery item i (same order) and is removed from
    its own ranking (leave-one-out). Queries with no other photo of the same dog in the
    gallery are skipped, since they cannot be answered correctly.
    """
    q = l2_normalize(np.asarray(query_emb, dtype=np.float64))
    g = l2_normalize(np.asarray(gallery_emb, dtype=np.float64))
    ql, gl = np.asarray(query_labels), np.asarray(gallery_labels)

    sim = q @ g.T
    if exclude_self:
        if sim.shape[0] != sim.shape[1]:
            raise ValueError("exclude_self requires queries and gallery to be the same items")
        np.fill_diagonal(sim, -np.inf)

    match = ql[:, None] == gl[None, :]
    if exclude_self:
        np.fill_diagonal(match, False)
    answerable = match.any(axis=1)
    if not answerable.any():
        raise ValueError("no query has a matching photo in the gallery")

    order = np.argsort(-sim, axis=1)
    hits = np.take_along_axis(match, order, axis=1)[answerable]  # (n_q, n_gallery) bool

    out: dict[str, float] = {"n_queries": int(answerable.sum())}
    for k in ks:
        out[f"recall@{k}"] = float(hits[:, :k].any(axis=1).mean())

    # Average precision per query: mean of precision@rank over the ranks of true matches.
    cum = np.cumsum(hits, axis=1)
    ranks = np.arange(1, hits.shape[1] + 1)
    precision_at_hit = (cum / ranks) * hits
    ap = precision_at_hit.sum(axis=1) / hits.sum(axis=1)
    out["mAP"] = float(ap.mean())
    return out
