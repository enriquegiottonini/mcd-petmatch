import json
import re

import numpy as np
import pytest
from PIL import Image

from petmatch.artifacts import file_digest
from petmatch.config import ROOT, load_params
from petmatch.index import GalleryIndex
from petmatch.release import problems, release

GATE = {
    "floors": {"s": {"recall@1": 0.9}},
    "max_regression": 0.0,
}


def _project(tmp_path, *, gallery_model=None, metrics_model=None, recall=0.95):
    """A tiny fake project laid out like the real one."""
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "reports").mkdir()
    ckpt = tmp_path / "artifacts/model.pt"
    ckpt.write_bytes(b"checkpoint-bytes")
    model_id = f"base/model@{file_digest(ckpt)}"

    idx = GalleryIndex(dim=2, model_name=gallery_model or model_id)
    idx.add(np.array([[1.0, 0.0], [0.0, 1.0]]), ["d1", "d2"], ["a/1.jpg", "b/2.jpg"])
    idx.save(tmp_path / "artifacts/gallery.npz")
    np.save(tmp_path / "artifacts/reference_scores.npy", np.array([0.9, 0.8], dtype=np.float32))

    def m(model, r):
        return {"model": model, "sets": {"s": {"clean": {"recall@1": r, "mAP": r}}}}

    (tmp_path / "reports/metrics.json").write_text(json.dumps(m(metrics_model or model_id, recall)))
    (tmp_path / "reports/metrics_pretrained.json").write_text(json.dumps(m("base/model", 0.5)))

    # a probe photo and the gallery photos (a/1.jpg, b/2.jpg) that exist on disk
    for rel in ("x/p.jpg", "a/1.jpg", "b/2.jpg"):
        path = tmp_path / "data/interim/dogfacenet" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(path)
    (tmp_path / "artifacts/probes.json").write_text(
        json.dumps({"paths": ["x/p.jpg"] * 6, "labels": ["d1"] * 6})
    )
    return model_id


PARAMS = {
    "gate": GATE,
    "model": {"name": "base/model"},
    "train": {"epochs": 1, "petfinder": "head"},
    "eval": {"seed": 1},
    "crop": {"model": "det/model", "prompts": {"head": "a dog head."}, "margin": 0.15,
             "threshold": 0.3},
}


def test_consistent_artifacts_are_releasable_and_get_provenance(tmp_path):
    model_id = _project(tmp_path)
    assert problems(tmp_path, PARAMS) == []
    out = release(tmp_path, PARAMS)
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["model_id"] == model_id
    names = [d["dataset"] for d in prov["trained_on"]]
    assert len(names) == 2 and "DogFaceNet" in names[0] and "PetFinder" in names[1]
    assert prov["trained_on"][0]["license"] == "CC-BY-4.0"
    assert prov["preprocessing"]["crop"]["detector"] == "det/model"
    assert prov["gallery"]["photos"] == 2 and prov["gallery"]["dogs"] == 2
    assert "probe photos are excluded" in prov["gallery"]["content"]
    assert (out / "model.pt").read_bytes() == b"checkpoint-bytes"
    assert (out / "gallery_images/a/1.jpg").is_file() and (out / "gallery_images/b/2.jpg").is_file()
    assert prov["gallery_images"]["count"] == 2 and prov["gallery_images"]["license"] == "CC-BY-4.0"
    assert all((out / "examples" / name).exists() for name in prov["examples"])


def test_gallery_built_for_another_checkpoint_is_refused(tmp_path):
    _project(tmp_path, gallery_model="base/model@deadbeef")
    assert any("gallery was built for" in p for p in problems(tmp_path, PARAMS))
    with pytest.raises(SystemExit, match="release refused"):
        release(tmp_path, PARAMS)
    assert not (tmp_path / "models").exists()


def test_metrics_for_another_checkpoint_are_refused(tmp_path):
    _project(tmp_path, metrics_model="base/model@deadbeef")
    assert any("metrics are for" in p for p in problems(tmp_path, PARAMS))


def test_failing_the_quality_gate_blocks_the_release(tmp_path):
    _project(tmp_path, recall=0.7)
    assert any("floor" in p for p in problems(tmp_path, PARAMS))


def test_release_is_refused_when_gallery_photos_are_missing(tmp_path):
    _project(tmp_path)
    (tmp_path / "data/interim/dogfacenet/a/1.jpg").unlink()
    assert any("gallery photos are missing" in p for p in problems(tmp_path, PARAMS))
    with pytest.raises(SystemExit, match="release refused"):
        release(tmp_path, PARAMS)


def test_missing_artifacts_are_reported(tmp_path):
    (tmp_path / "artifacts").mkdir()
    assert any("missing" in p for p in problems(tmp_path, PARAMS))


# --- the real release committed in models/ -------------------------------------------------
@pytest.mark.skipif(not (ROOT / "models/model.pt").exists(), reason="no release published yet")
def test_committed_release_is_internally_consistent():
    models = ROOT / "models"
    prov = json.loads((models / "provenance.json").read_text())
    gallery_model = str(np.load(models / "gallery.npz", allow_pickle=False)["model_name"])
    expected = f"{prov['base_model']['name']}@{file_digest(models / 'model.pt')}"
    assert gallery_model == prov["model_id"] == expected
    assert (models / "reference_scores.npy").exists()
    assert prov["examples"] and all((models / "examples" / n).exists() for n in prov["examples"])
    gallery = np.load(models / "gallery.npz", allow_pickle=False)
    assert all((models / "gallery_images" / str(s)).is_file() for s in set(gallery["sources"]))


def test_dockerfile_bakes_the_same_base_model_as_params():
    text = (ROOT / "Dockerfile").read_text()
    baked = re.search(r"ARG BASE_MODEL=(\S+)", text).group(1)
    assert baked == load_params()["model"]["name"]


def test_dockerfile_bakes_the_same_head_detector_as_params():
    text = (ROOT / "Dockerfile").read_text()
    baked = re.search(r"ARG CROP_MODEL=(\S+)", text).group(1)
    assert baked == load_params()["crop"]["model"]


def test_provenance_says_so_when_petfinder_was_not_used_for_training():
    from petmatch.release import preprocessing, trained_on

    params = {**PARAMS, "train": {"petfinder": "none"}}
    assert [d["dataset"][:10] for d in trained_on(params)] == ["DogFaceNet"]
    assert preprocessing(params) == {"crop": None}
    full = {**PARAMS, "train": {"petfinder": "full"}}
    assert trained_on(full)[1]["photos"] == "whole photos" and preprocessing(full) == {"crop": None}
