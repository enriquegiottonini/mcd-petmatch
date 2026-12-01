import numpy as np
import pytest
from PIL import Image

from petmatch import perturb
from petmatch.data import dataset_report, list_images
from petmatch.index import GalleryIndex
from petmatch.metrics import retrieval_metrics
from petmatch.splits import split_identities


def _clustered(n_dogs=6, per_dog=4, dim=16, noise=0.05, seed=0):
    """Synthetic embeddings: photos of the same dog sit close together."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_dogs, dim))
    emb = np.vstack([c + noise * rng.normal(size=(per_dog, dim)) for c in centers])
    labels = np.repeat([f"dog{i}" for i in range(n_dogs)], per_dog)
    return emb, labels


# --- splits -------------------------------------------------------------------------------
def test_split_is_identity_disjoint_and_deterministic():
    labels = [f"d{i}" for i in range(50) for _ in range(3)]
    a = split_identities(labels, 0.2, seed=1)
    b = split_identities(labels, 0.2, seed=1)
    assert a == b
    assert not set(a["train"]) & set(a["test"])
    assert len(a["test"]) == 10


def test_single_photo_dogs_never_go_to_test():
    labels = ["a", "a", "b", "b", "c", "lonely"]
    s = split_identities(labels, test_frac=0.5, seed=0)
    assert "lonely" not in s["test"]
    assert "lonely" in s["train"]


# --- metrics ------------------------------------------------------------------------------
def test_perfect_embeddings_give_perfect_scores():
    emb, labels = _clustered()
    r = retrieval_metrics(emb, labels, emb, labels, ks=(1, 5), exclude_self=True)
    assert r["recall@1"] == 1.0
    assert r["mAP"] == pytest.approx(1.0)


def test_random_embeddings_are_near_chance():
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(120, 32))
    labels = np.repeat([f"d{i}" for i in range(30)], 4)
    r = retrieval_metrics(emb, labels, emb, labels, ks=(1,), exclude_self=True)
    assert r["recall@1"] < 0.2  # chance is 3/119 ~ 0.03


def test_exclude_self_prevents_trivial_match():
    emb, labels = _clustered(n_dogs=3, per_dog=1)  # no other photo of any dog
    with pytest.raises(ValueError):
        retrieval_metrics(emb, labels, emb, labels, exclude_self=True)


# --- index --------------------------------------------------------------------------------
def test_search_returns_best_photo_per_dog_in_order():
    emb, labels = _clustered()
    idx = GalleryIndex(dim=16, model_name="fake")
    idx.add(emb, list(labels))
    res = idx.search(emb[0], k=3)
    assert res[0]["dog_id"] == "dog0"
    assert len({r["dog_id"] for r in res}) == 3
    assert res[0]["score"] >= res[1]["score"]


def test_index_roundtrip_and_model_mismatch(tmp_path):
    emb, labels = _clustered()
    idx = GalleryIndex(dim=16, model_name="model-a")
    idx.add(emb, list(labels))
    idx.save(tmp_path / "g.npz")
    assert len(GalleryIndex.load(tmp_path / "g.npz", expected_model="model-a")) == len(idx)
    with pytest.raises(ValueError, match="rebuild"):
        GalleryIndex.load(tmp_path / "g.npz", expected_model="model-b")


# --- perturbations ------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(perturb.PERTURBATIONS))
def test_perturbations_keep_size_and_are_deterministic(name):
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    a, b = perturb.apply(name, img, seed=3), perturb.apply(name, img, seed=3)
    assert a.size == img.size
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_low_light_is_darker():
    img = Image.new("RGB", (32, 32), (200, 200, 200))
    assert np.asarray(perturb.apply("low_light", img)).mean() < 200


# --- data ---------------------------------------------------------------------------------
def test_list_images_and_report(tmp_path):
    for dog, n in {"1": 3, "2": 1, "3": 2}.items():
        (tmp_path / "nested" / dog).mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (8, 8)).save(tmp_path / "nested" / dog / f"{i}.jpg")
    paths_, labels = list_images(tmp_path)
    assert len(paths_) == 6
    rep = dataset_report(labels)
    assert rep["n_dogs"] == 3
    assert rep["dogs_with_1_image"] == 1
    assert rep["dogs_with_3plus"] == 1


# --- rank_with_target (source vs target app) ----------------------------------------------
def test_rank_with_target_marks_a_near_duplicate_as_found_at_rank_one():
    emb, labels = _clustered()
    idx = GalleryIndex(dim=16, model_name="fake")
    idx.add(emb, list(labels))
    query = emb[0] + 0.01          # a photo of dog0, which has 4 other photos in the gallery
    target = query.copy()          # an identical-looking target must beat every gallery dog
    r = idx.rank_with_target(query, target, k=3)
    assert r["found"] and r["target_rank"] == 1 and r["matches"][0]["is_target"]
    assert r["candidates"] == 6 + 1 and len(r["matches"]) == 3
    assert [m["rank"] for m in r["matches"]] == [1, 2, 3]


def test_rank_with_target_reports_rank_when_the_target_is_not_in_the_top_k():
    emb, labels = _clustered()
    idx = GalleryIndex(dim=16, model_name="fake")
    idx.add(emb, list(labels))
    other_dog = emb[-1]            # a different dog entirely
    r = idx.rank_with_target(emb[0], other_dog, k=1)
    assert not r["found"] and r["target_rank"] > 1
    assert not r["matches"][0]["is_target"] and len(r["matches"]) == 1


def test_rank_with_target_does_not_modify_the_index():
    emb, labels = _clustered()
    idx = GalleryIndex(dim=16, model_name="fake")
    idx.add(emb, list(labels))
    before = (len(idx), idx.embeddings.copy())
    idx.rank_with_target(emb[0], emb[1], k=5)
    assert len(idx) == before[0] and np.array_equal(idx.embeddings, before[1])
    assert "your target" not in idx.dog_ids


def test_rank_with_target_returns_the_best_photo_of_each_dog():
    emb, labels = _clustered(n_dogs=3, per_dog=2)
    idx = GalleryIndex(dim=16, model_name="fake")
    idx.add(emb, list(labels), [f"{lab}/{i}.jpg" for i, lab in enumerate(labels)])
    r = idx.rank_with_target(emb[0], emb[4], k=4)
    by_dog = {m["dog_id"]: m for m in r["matches"] if not m["is_target"]}
    assert by_dog["dog0"]["source"] == "dog0/0.jpg"          # the photo nearest the query
    assert all(m["source"] is None for m in r["matches"] if m["is_target"])
