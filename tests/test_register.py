import json

import pytest

pytest.importorskip("torch")
mlflow = pytest.importorskip("mlflow")

from petmatch.model import EmbeddingNet, checkpoint_digest, save_checkpoint  # noqa: E402
from petmatch.register import MODEL_NAME, fetch_production, register  # noqa: E402
from test_train import TinyBackbone  # noqa: E402

GATE = {"floors": {"s": {"recall@1": 0.9}}, "max_regression": 0.0}
PARAMS = {"gate": GATE}


def _metrics(model_id, r1):
    return {"model": model_id, "sets": {"s": {"clean": {"recall@1": r1, "mAP": r1}}}}


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow writes mlruns/ relative to the cwd
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    ckpt = tmp_path / "model.pt"
    save_checkpoint(ckpt, "tiny", EmbeddingNet(TinyBackbone(), 1))
    pretrained = tmp_path / "pre.json"
    pretrained.write_text(json.dumps(_metrics("tiny", 0.5)))
    return ckpt, f"tiny@{checkpoint_digest(ckpt)}", pretrained, tmp_path


def test_passing_model_gets_production_alias_and_can_be_fetched(env):
    ckpt, model_id, pretrained, tmp = env
    metrics = tmp / "m.json"
    metrics.write_text(json.dumps(_metrics(model_id, 0.95)))

    result = register(ckpt, metrics, pretrained, PARAMS)
    assert result["alias"] == "production" and result["failures"] == []

    out = fetch_production(tmp / "fetched" / "model.pt")
    assert out.read_bytes() == ckpt.read_bytes()
    alias = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "production")
    assert alias.tags["digest"] == checkpoint_digest(ckpt)


def test_failing_model_is_only_a_candidate(env):
    ckpt, model_id, pretrained, tmp = env
    metrics = tmp / "m.json"
    metrics.write_text(json.dumps(_metrics(model_id, 0.6)))
    result = register(ckpt, metrics, pretrained, PARAMS)
    assert result["alias"] == "candidate" and result["failures"]
    with pytest.raises(mlflow.exceptions.MlflowException):
        mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "production")


def test_metrics_for_a_different_checkpoint_are_refused(env):
    ckpt, _, pretrained, tmp = env
    metrics = tmp / "m.json"
    metrics.write_text(json.dumps(_metrics("tiny@deadbeef", 0.99)))
    with pytest.raises(SystemExit, match="rerun the evaluate"):
        register(ckpt, metrics, pretrained, PARAMS)
