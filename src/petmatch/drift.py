"""Monitoring: has the live traffic drifted, and is it time to retrain?

    python -m petmatch.drift      writes reports/drift.json, exit code 2 if retraining is advised

Two independent signals:
  * drift   - the distribution of top-1 similarity scores of recent searches vs the reference
              saved when the gallery was built (PSI and KS statistic);
  * outcome - how often users confirmed (via /feedback) that the right dog was ranked 1st / 5th.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from petmatch.config import ROOT, load_params


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with quantile bins taken from the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_frac = np.histogram(reference, edges)[0] / len(reference)
    cur_frac = np.histogram(current, edges)[0] / len(current)
    ref_frac, cur_frac = np.clip(ref_frac, 1e-4, None), np.clip(cur_frac, 1e-4, None)
    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Largest gap between the two empirical CDFs (0 = identical, 1 = disjoint)."""
    grid = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def drift_report(reference: np.ndarray, queries: list[dict], cfg: dict) -> dict:
    scores = np.array([q["top1_score"] for q in queries if q.get("top1_score") is not None])
    if len(scores) < cfg["min_queries"]:
        return {"status": "insufficient_data", "n_queries": len(scores)}
    value = psi(reference, scores)
    status = "alert" if value >= cfg["psi_alert"] else "warn" if value >= cfg["psi_warn"] else "ok"
    return {
        "status": status,
        "n_queries": len(scores),
        "psi": round(value, 4),
        "ks": round(ks_statistic(reference, scores), 4),
        "reference_mean_score": round(float(reference.mean()), 4),
        "recent_mean_score": round(float(scores.mean()), 4),
    }


def feedback_summary(queries: list[dict], feedback: list[dict], cfg: dict) -> dict:
    """Recall@1 / @5 from confirmed outcomes, joining feedback to the search that produced it."""
    by_id = {q["query_id"]: q for q in queries}
    hits1 = hits5 = n = 0
    for fb in feedback:
        q = by_id.get(fb["query_id"])
        if q is None:
            continue
        n += 1
        correct = fb.get("correct_dog_id")
        if correct is not None:
            hits1 += q["matches"][:1] == [correct]
            hits5 += correct in q["matches"][:5]
    out = {"n_feedback": n}
    if n >= cfg["min_feedback"]:
        out |= {"recall@1": round(hits1 / n, 4), "recall@5": round(hits5 / n, 4)}
    return out


def advise(drift: dict, outcome: dict, cfg: dict) -> dict:
    reasons = []
    if drift["status"] == "alert":
        reasons.append(f"score distribution drifted (PSI {drift['psi']})")
    floor = cfg["retrain_below_recall_at_1"]
    if "recall@1" in outcome and outcome["recall@1"] < floor:
        reasons.append(f"feedback recall@1 {outcome['recall@1']} below {floor}")
    return {"retrain_recommended": bool(reasons), "reasons": reasons}


def main() -> None:
    params = load_params()
    cfg = params["monitor"]
    log_dir = ROOT / "logs"
    reference = np.load(ROOT / params["data"]["artifacts_dir"] / "reference_scores.npy")
    queries = read_jsonl(log_dir / "queries.jsonl")
    feedback = read_jsonl(log_dir / "feedback.jsonl")

    drift = drift_report(reference, queries, cfg)
    outcome = feedback_summary(queries, feedback, cfg)
    report = {"drift": drift, "feedback": outcome, **advise(drift, outcome, cfg)}
    out = ROOT / params["data"]["reports_dir"] / "drift.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if report["retrain_recommended"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
