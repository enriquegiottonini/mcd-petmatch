import csv
import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from petmatch.baselines import ColorHistEmbedder
from petmatch.embed import embed_paths
from petmatch.evalsets import subsample_dogs
from petmatch.evaluate import evaluate_set
from petmatch.petfinder import build_index, extract_train, select_groups
from petmatch.validate import duplicates_across_splits, unreadable_images

# --- petfinder ----------------------------------------------------------------------------
ROWS = [
    {"PetID": "a", "Type": "1", "Quantity": "1"},   # dog, alone, 3 photos -> keep
    {"PetID": "b", "Type": "1", "Quantity": "3"},   # litter -> drop (mixed identities)
    {"PetID": "c", "Type": "2", "Quantity": "1"},   # cat -> drop
    {"PetID": "d", "Type": "1", "Quantity": "1"},   # dog, alone, 1 photo -> drop
]
FILES = ["a-1.jpg", "a-2.jpg", "a-3.jpg", "b-1.jpg", "b-2.jpg", "c-1.jpg", "c-2.jpg", "d-1.jpg"]


def test_select_groups_filters_type_quantity_and_photo_count():
    assert select_groups(ROWS, FILES, min_photos=2) == {"a": ["a-1.jpg", "a-2.jpg", "a-3.jpg"]}


def _fake_petfinder_zip(path):
    with zipfile.ZipFile(path, "w") as z:
        lines = ["PetID,Type,Quantity"]
        lines += [f"{r['PetID']},{r['Type']},{r['Quantity']}" for r in ROWS]
        z.writestr("train/train.csv", "\n".join(lines))
        z.writestr("train/other.csv", "ignored")
        for fn in FILES:
            buf = io.BytesIO()
            Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="JPEG")
            z.writestr(f"train_images/{fn}", buf.getvalue())
        z.writestr("test_images/zzz-1.jpg", b"not extracted")


def test_extract_and_build_index(tmp_path):
    zip_path, out = tmp_path / "pf.zip", tmp_path / "out"
    _fake_petfinder_zip(zip_path)
    extract_train(zip_path, out)
    extract_train(zip_path, out)  # idempotent
    assert not (out / "test_images").exists()
    assert not (out / "train" / "other.csv").exists()
    idx = build_index(out, min_photos=2)
    assert set(idx["labels"]) == {"a"} and len(idx["paths"]) == 3
    with open(out / "train" / "train.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 4


def test_missing_zip_gives_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="data/raw"):
        extract_train(tmp_path / "nope.zip", tmp_path / "out")


def test_extract_rejects_path_traversal(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("train_images/../../evil.jpg", b"x")
    with pytest.raises(ValueError, match="unsafe"):
        extract_train(bad, tmp_path / "out")


# --- eval sets ----------------------------------------------------------------------------
def test_subsample_keeps_whole_dogs_and_is_deterministic():
    labels = np.repeat([f"d{i}" for i in range(20)], 3)
    files = [f"{i}.jpg" for i in range(len(labels))]
    f1, l1 = subsample_dogs(files, labels, max_dogs=5, seed=1)
    f2, l2 = subsample_dogs(files, labels, max_dogs=5, seed=1)
    assert f1 == f2 and list(l1) == list(l2)
    assert len(set(l1)) == 5 and len(f1) == 15  # all 3 photos of each chosen dog
    assert subsample_dogs(files, labels, None, 1)[0] == files


# --- colour baseline ----------------------------------------------------------------------
def _save(path, color, size=(32, 32)):
    Image.new("RGB", size, color).save(path)


def test_color_hist_embeddings_are_normalised_and_discriminate_colours():
    emb = ColorHistEmbedder()
    imgs = [Image.new("RGB", (40, 40), c) for c in [(250, 0, 0), (250, 0, 0), (0, 0, 250)]]
    e = emb.embed(imgs)
    assert np.allclose(np.linalg.norm(e, axis=1), 1.0)
    assert e[0] @ e[1] == pytest.approx(1.0)
    assert e[0] @ e[2] < 0.1


def test_embed_paths_applies_transform_with_index(tmp_path):
    files = []
    for i in range(3):
        p = tmp_path / f"{i}.png"
        _save(p, (200, 200, 200))
        files.append(p)
    seen = []

    def tf(img, i):
        seen.append(i)
        return img

    out = embed_paths(ColorHistEmbedder(), files, batch=2, transform=tf)
    assert out.shape[0] == 3 and seen == [0, 1, 2]


def test_evaluate_set_reports_clean_and_every_perturbation(tmp_path):
    files, labels = [], []
    colors = {"red": (220, 30, 30), "green": (30, 220, 30), "blue": (30, 30, 220)}
    for dog, color in colors.items():
        for k in range(2):
            p = tmp_path / f"{dog}{k}.png"
            _save(p, color)
            files.append(p)
            labels.append(dog)
    res = evaluate_set(ColorHistEmbedder(), files, np.array(labels), ["noise", "blur"], (1,))
    assert set(res) == {"clean", "noise", "blur"}
    assert res["clean"]["recall@1"] == 1.0


# --- validation ---------------------------------------------------------------------------
def test_unreadable_images_detected(tmp_path):
    good, bad = tmp_path / "g.png", tmp_path / "b.png"
    _save(good, (1, 2, 3))
    bad.write_bytes(b"garbage")
    assert unreadable_images([good, bad]) == [str(bad)]


def test_cross_split_duplicates_detected(tmp_path):
    a, b, c = tmp_path / "a.png", tmp_path / "b.png", tmp_path / "c.png"
    _save(a, (9, 9, 9))
    _save(b, (9, 9, 9))   # byte-identical to a, but under a test dog
    _save(c, (100, 0, 0))
    labels = ["train_dog", "test_dog", "test_dog"]
    assert duplicates_across_splits([a, b, c], labels, {"train_dog"}, {"test_dog"}) == 1
