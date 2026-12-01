import json

import numpy as np
import pytest
from PIL import Image

from petmatch.crop import apply_boxes
from petmatch.datasets import training_records
from petmatch.detect import chunk_slice, merge, record
from petmatch.splits import petfinder_split


# --- identity split -----------------------------------------------------------------------
def test_petfinder_split_keeps_the_given_test_dogs_and_is_disjoint():
    labels = [f"d{i}" for i in range(40) for _ in range(2)]
    test = ["d1", "d7", "d30"]
    s = petfinder_split(labels, test, val_frac=0.1, seed=3)
    assert s["test"] == sorted(test)
    assert not set(s["train"]) & set(s["val"])
    assert not (set(s["train"]) | set(s["val"])) & set(test)
    assert set(s["train"]) | set(s["val"]) | set(s["test"]) == {f"d{i}" for i in range(40)}
    assert petfinder_split(labels, test, 0.1, 3) == s                       # deterministic


# --- chunking for the cluster job array ---------------------------------------------------
@pytest.mark.parametrize("n_items,n_chunks", [(10, 3), (21045, 8), (5, 8), (0, 4)])
def test_chunks_cover_everything_exactly_once(n_items, n_chunks):
    ranges = [chunk_slice(n_items, i, n_chunks) for i in range(n_chunks)]
    covered = [x for a, b in ranges for x in range(a, b)]
    assert covered == list(range(n_items))
    sizes = [b - a for a, b in ranges]
    assert max(sizes) - min(sizes) <= 1


def test_chunk_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        chunk_slice(10, 3, 3)


# --- merge and apply ------------------------------------------------------------------------
@pytest.fixture()
def project(tmp_path, monkeypatch):
    """A tiny PetFinder-like project on disk plus the params that point at it."""
    monkeypatch.setenv("PETMATCH_ROOT", str(tmp_path))
    import petmatch.config as config

    monkeypatch.setattr(config, "ROOT", tmp_path)
    for mod in ("petmatch.detect", "petmatch.datasets", "petmatch.crop"):
        monkeypatch.setattr(f"{mod}.paths", config.paths, raising=False)
    params = {
        "data": {"dir": "data", "artifacts_dir": "artifacts", "reports_dir": "reports"},
        "petfinder": {"zip_name": "x.zip"},
        "crop": {"model": "m", "prompts": {"head": "a dog head."}, "margin": 0.0},
        "train": {"val_frac": 0.5, "seed": 1},
    }
    (tmp_path / "reports").mkdir()
    pf = tmp_path / "data/interim/petfinder"
    rels = []
    for dog in ("a", "b", "c", "d"):
        for k in range(2):
            rel = f"train_images/{dog}-{k}.jpg"
            (pf / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 20), (k * 50, 10, 10)).save(pf / rel)
            rels.append((rel, dog))
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/processed/petfinder_index.json").write_text(
        json.dumps({"paths": [r for r, _ in rels], "labels": [d for _, d in rels]})
    )
    return params, tmp_path, [r for r, _ in rels]


def test_merge_requires_full_coverage_and_reports_stats(project):
    params, root, rels = project
    parts = root / "parts"
    parts.mkdir()
    half = len(rels) // 2
    box = record((40, 20), ((4, 2, 24, 18), 0.8))
    (parts / "chunk_000_of_002.json").write_text(json.dumps({r: box for r in rels[:half]}))
    with pytest.raises(SystemExit, match="4 missing"):
        merge(params, "head", parts)

    miss = record((40, 20), None)
    (parts / "chunk_001_of_002.json").write_text(json.dumps({r: miss for r in rels[half:]}))
    stats = merge(params, "head", parts)
    assert stats["n_photos"] == 8 and stats["detection_rate"] == 0.5
    assert (root / "boxes/petfinder_head.json").exists()


def test_apply_boxes_crops_found_photos_and_keeps_the_rest(project):
    params, root, rels = project
    boxes = {rel: record((40, 20), ((10, 0, 30, 20), 0.9) if i % 2 == 0 else None)
             for i, rel in enumerate(rels)}
    (root / "boxes").mkdir()
    (root / "boxes/petfinder_head.json").write_text(json.dumps(boxes))
    out = apply_boxes(params, "head")
    assert out == {"n_photos": 8, "n_found": 4}
    crops = root / "data/interim/petfinder_crops/head"
    assert Image.open(crops / rels[0]).size == (20, 20)          # a square around the box
    assert Image.open(crops / rels[1]).size == (40, 20)          # nothing found: untouched


# --- training records -----------------------------------------------------------------------
def test_training_records_namespace_dogs_and_respect_the_splits(project):
    params, root, rels = project
    dfn = root / "data/interim/dogfacenet/after"
    for dog in ("1", "2", "3"):
        (dfn / dog).mkdir(parents=True, exist_ok=True)
        for k in range(2):
            Image.new("RGB", (8, 8)).save(dfn / dog / f"{dog}.{k}.jpg")
    split = {"train": ["1", "2", "3"], "test": []}
    (root / "data/processed/split.json").write_text(json.dumps(split))
    (root / "data/processed/petfinder_split.json").write_text(
        json.dumps({"train": ["a", "b"], "val": ["c"], "test": ["d"]})
    )

    only_dfn = training_records(params, "none")
    assert set(only_dfn["val"]) == {"dogfacenet"}
    assert all(k.startswith("dfn:") for k in only_dfn["train"][1])

    both = training_records(params, "full")
    files, keys = both["train"]
    pf_keys = {k for k in keys if k.startswith("pf:")}
    assert pf_keys == {"pf:a", "pf:b"}                          # train dogs only: no val, no test
    assert set(map(str, both["val"]["petfinder"][1])) == {"c"}
    assert not any("d-" in str(f) for f in files)      # the test dog never reaches training
    assert len(set(keys)) == len(pf_keys) + len({k for k in keys if k.startswith("dfn:")})


def test_cropped_training_needs_the_crops_to_exist(project):
    params, root, _ = project
    (root / "data/processed/split.json").write_text(json.dumps({"train": ["1"], "test": []}))
    (root / "data/interim/dogfacenet/after/1").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(root / "data/interim/dogfacenet/after/1/1.0.jpg")
    Image.new("RGB", (8, 8)).save(root / "data/interim/dogfacenet/after/1/1.1.jpg")
    (root / "data/processed/petfinder_split.json").write_text(
        json.dumps({"train": ["a"], "val": ["b"], "test": ["c"]})
    )
    with pytest.raises(SystemExit, match="--apply"):
        training_records(params, "head")


def test_unknown_petfinder_mode_is_rejected():
    with pytest.raises(ValueError):
        training_records({"train": {}}, "maybe")


_ = np  # numpy is used by fixtures indirectly


def test_committed_detection_report_is_the_real_one():
    """Guards against a test writing its fake stats into the repo's reports/ (it happened once)."""
    from petmatch.config import ROOT

    report = ROOT / "reports" / "detect_head.json"
    if not report.exists():
        pytest.skip("no detection report")
    stats = json.loads(report.read_text())
    assert stats["n_photos"] == 21045 and stats["model"] == "IDEA-Research/grounding-dino-tiny"
