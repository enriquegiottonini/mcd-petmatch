"""Quality gate: decide from evaluation metrics whether a model may go to production.

Pure json + yaml, so CI can run it without torch:   python -m petmatch.gate
"""

from __future__ import annotations

import json
import sys

from petmatch.config import ROOT, load_params

REGRESSION_METRICS = ("recall@1", "mAP")


def check(metrics: dict, pretrained: dict, gate: dict) -> list[str]:
    """Return a list of failure messages (empty = the model passes)."""
    failures = []
    for set_name, floors in gate["floors"].items():
        if set_name not in metrics["sets"]:
            failures.append(f"metrics have no eval set {set_name!r}")
            continue
        clean = metrics["sets"][set_name]["clean"]
        for metric, floor in floors.items():
            if clean[metric] < floor:
                failures.append(f"{set_name} clean {metric} {clean[metric]:.3f} < floor {floor}")
        old = pretrained["sets"][set_name]["clean"]
        for metric in REGRESSION_METRICS:
            if clean[metric] < old[metric] - gate["max_regression"]:
                failures.append(
                    f"{set_name} clean {metric} {clean[metric]:.3f} regresses vs "
                    f"pretrained {old[metric]:.3f}"
                )
    return failures


def main() -> None:
    gate = load_params()["gate"]
    metrics = json.loads((ROOT / "reports/metrics.json").read_text())
    pretrained = json.loads((ROOT / "reports/metrics_pretrained.json").read_text())
    failures = check(metrics, pretrained, gate)
    print(f"model: {metrics['model']}")
    if failures:
        print("GATE FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("gate passed")


if __name__ == "__main__":
    main()
