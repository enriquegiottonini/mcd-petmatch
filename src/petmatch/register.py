"""Register a trained checkpoint in the MLflow Model Registry, gated on its metrics.

    python -m petmatch.register            register artifacts/model.pt (alias: production|candidate)
    python -m petmatch.register fetch      download the production checkpoint to artifacts/model.pt

The checkpoint is promoted to the `production` alias only if the quality gate passes;
otherwise it is stored with the `candidate` alias so it can be inspected but never served by
accident. Metrics must belong to this exact checkpoint (matched by digest), so a stale
reports/metrics.json can never promote a different model.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from petmatch import gate as gate_mod
from petmatch.config import ROOT, load_params
from petmatch.model import checkpoint_digest, load_checkpoint

MODEL_NAME = "petmatch-embedder"


def register(checkpoint: Path, metrics_path: Path, pretrained_path: Path, params: dict) -> dict:
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    ckpt = load_checkpoint(checkpoint)
    digest = checkpoint_digest(checkpoint)
    model_id = f"{ckpt['base']}@{digest}"
    metrics = json.loads(metrics_path.read_text())
    if metrics["model"] != model_id:
        raise SystemExit(
            f"reports are for {metrics['model']!r} but the checkpoint is {model_id!r}; "
            "rerun the evaluate stage before registering"
        )
    failures = gate_mod.check(metrics, json.loads(pretrained_path.read_text()), params["gate"])

    mlflow.set_experiment("petmatch")
    with mlflow.start_run(run_name=f"register-{digest}") as run:
        mlflow.log_param("model_id", model_id)
        for set_name, conds in metrics["sets"].items():
            mlflow.log_metrics(
                {
                    f"{set_name}/clean/{k.replace('@', '_at_')}": v
                    for k, v in conds["clean"].items()
                }
            )
        mlflow.set_tag("gate", "failed" if failures else "passed")
        mlflow.log_artifact(str(checkpoint), artifact_path="checkpoint")

    client = MlflowClient()
    try:
        client.create_registered_model(MODEL_NAME)
    except MlflowException:
        pass  # already exists
    version = client.create_model_version(
        MODEL_NAME,
        source=f"{run.info.artifact_uri}/checkpoint",
        run_id=run.info.run_id,
        tags={"digest": digest, "gate": "failed" if failures else "passed"},
    )
    alias = "candidate" if failures else "production"
    client.set_registered_model_alias(MODEL_NAME, alias, version.version)
    return {"model_id": model_id, "version": version.version, "alias": alias, "failures": failures}


def fetch_production(out: Path) -> Path:
    """Download the checkpoint currently aliased `production`."""
    import mlflow
    from mlflow import MlflowClient

    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "production")
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=version.source))
    src = next(local.glob("*.pt"))
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)
    return out


def main() -> None:
    params = load_params()
    out = ROOT / "artifacts/model.pt"
    if sys.argv[1:] == ["fetch"]:
        print(f"production checkpoint -> {fetch_production(out)}")
        return
    if sys.argv[1:]:
        sys.exit("usage: python -m petmatch.register [fetch]")
    result = register(
        out, ROOT / "reports/metrics.json", ROOT / "reports/metrics_pretrained.json", params
    )
    print(json.dumps(result, indent=2))
    if result["failures"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
