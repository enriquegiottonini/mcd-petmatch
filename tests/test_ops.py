"""Tests for the MLOps layer: quality gate, drift monitoring, probe split. No torch needed."""

import json

import numpy as np
import pytest

from petmatch import drift, gate
from petmatch.config import ROOT, load_params
from petmatch.index import reference_scores, split_probes

GATE = {
    "floors": {
        "dogfacenet_val": {"recall@1": 0.95, "mAP": 0.88},
        "petfinder": {"recall@1": 0.75, "mAP": 0.55},
    },
    "max_regression": 0.0,
}


def _metrics(d_r1, d_map, p_r1, p_map, model="m@abc"):
    return {
        "model": model,
        "sets": {
            "dogfacenet_val": {"clean": {"recall@1": d_r1, "mAP": d_map}},
            "petfinder": {"clean": {"recall@1": p_r1, "mAP": p_map}},
        },
    }


PRETRAINED = _metrics(0.94, 0.81, 0.75, 0.545)


# --- quality gate -------------------------------------------------------------------------
def test_gate_passes_a_good_model():
    assert gate.check(_metrics(0.98, 0.90, 0.78, 0.59), PRETRAINED, GATE) == []


def test_gate_fails_below_floor():
    failures = gate.check(_metrics(0.98, 0.90, 0.70, 0.59), PRETRAINED, GATE)
    assert any("petfinder" in f and "floor" in f for f in failures)


def test_gate_fails_on_regression_against_pretrained():
    strong_pretrained = _metrics(0.97, 0.89, 0.80, 0.60)
    failures = gate.check(_metrics(0.98, 0.90, 0.78, 0.59), strong_pretrained, GATE)
    assert any("regresses" in f for f in failures)


def test_gate_reports_missing_eval_set():
    bad = {"model": "m", "sets": {"dogfacenet_val": _metrics(1, 1, 1, 1)["sets"]["dogfacenet_val"]}}
    assert any("no eval set" in f for f in gate.check(bad, PRETRAINED, GATE))


def test_committed_metrics_pass_the_gate():
    """The metrics in the repo must clear the gate, or CI (and registration) would fail."""
    metrics = json.loads((ROOT / "reports/metrics.json").read_text())
    pretrained = json.loads((ROOT / "reports/metrics_pretrained.json").read_text())
    assert gate.check(metrics, pretrained, load_params()["gate"]) == []


# --- drift --------------------------------------------------------------------------------
CFG = {
    "min_queries": 30, "psi_warn": 0.1, "psi_alert": 0.25,
    "min_feedback": 4, "retrain_below_recall_at_1": 0.7,
}


def test_psi_is_zero_for_same_distribution_and_large_for_shifted():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.8, 0.05, 2000)
    assert drift.psi(ref, rng.normal(0.8, 0.05, 2000)) < 0.05
    assert drift.psi(ref, rng.normal(0.5, 0.05, 2000)) > 0.25


def test_ks_statistic_bounds():
    a = np.linspace(0, 1, 100)
    assert drift.ks_statistic(a, a) == 0.0
    assert drift.ks_statistic(a, a + 10) == 1.0


def _queries(scores):
    return [
        {"query_id": str(i), "top1_score": s, "matches": ["a", "b"]} for i, s in enumerate(scores)
    ]


def test_drift_report_statuses():
    rng = np.random.default_rng(1)
    ref = rng.normal(0.8, 0.05, 1000)
    assert drift.drift_report(ref, _queries(ref[:5]), CFG)["status"] == "insufficient_data"
    assert drift.drift_report(ref, _queries(rng.normal(0.8, 0.05, 200)), CFG)["status"] == "ok"
    shifted = drift.drift_report(ref, _queries(rng.normal(0.55, 0.05, 200)), CFG)
    assert shifted["status"] == "alert"
    assert shifted["recent_mean_score"] < shifted["reference_mean_score"]


def test_feedback_summary_joins_on_query_id_and_handles_not_found():
    qs = [
        {"query_id": "1", "matches": ["a", "b", "c"]},
        {"query_id": "2", "matches": ["x", "a", "c"]},
        {"query_id": "3", "matches": ["x", "y", "z"]},
        {"query_id": "4", "matches": ["a", "b", "c"]},
    ]
    fb = [
        {"query_id": "1", "correct_dog_id": "a"},   # rank 1
        {"query_id": "2", "correct_dog_id": "a"},   # rank 2
        {"query_id": "3", "correct_dog_id": None},  # not in results
        {"query_id": "4", "correct_dog_id": "c"},   # rank 3
        {"query_id": "unknown", "correct_dog_id": "a"},  # ignored
    ]
    s = drift.feedback_summary(qs, fb, CFG)
    assert s == {"n_feedback": 4, "recall@1": 0.25, "recall@5": 0.75}


def test_feedback_below_min_is_not_reported():
    s = drift.feedback_summary(_queries([0.9]), [{"query_id": "0", "correct_dog_id": "a"}], CFG)
    assert s == {"n_feedback": 1}


def test_advise_recommends_retraining_on_drift_or_poor_feedback():
    ok = {"status": "ok"}
    assert not drift.advise(ok, {"recall@1": 0.9}, CFG)["retrain_recommended"]
    assert drift.advise({"status": "alert", "psi": 0.4}, {}, CFG)["retrain_recommended"]
    assert drift.advise(ok, {"recall@1": 0.5}, CFG)["retrain_recommended"]


# --- probes and reference scores -------------------------------------------------------------
def test_split_probes_holds_out_last_photo_but_never_empties_a_dog():
    sources = ["a/1", "a/2", "a/3", "b/1", "b/2", "c/1"]
    labels = ["a", "a", "a", "b", "b", "c"]
    gallery, probes = split_probes(sources, labels, probes_per_dog=1)
    assert sorted(gallery + probes) == list(range(6))
    assert [sources[i] for i in probes] == ["a/3", "b/2"]   # c has a single photo: stays in gallery
    assert {labels[i] for i in gallery} == {"a", "b", "c"}
    g2, p2 = split_probes(sources, labels, probes_per_dog=5)
    assert {labels[i] for i in g2} == {"a", "b", "c"} and len(p2) == 3


def test_reference_scores_are_nearest_other_photo_similarity():
    emb = np.array([[1.0, 0], [0.9, 0.1], [0, 1.0]])
    ref = reference_scores(emb)
    assert ref.shape == (3,)
    assert ref[0] == pytest.approx(ref[1], abs=0.01) and ref[0] > ref[2]
