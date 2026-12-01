import io
import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from petmatch.index import GalleryIndex  # noqa: E402
from petmatch.serve import create_app  # noqa: E402


class FakeEmbedder:
    """Embeds an image as its mean colour, so equal-coloured photos 'match'."""

    name = "fake"

    def embed(self, images):
        v = np.array([np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) for im in images])
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def _png(color):
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client():
    emb = FakeEmbedder()
    idx = GalleryIndex(dim=3, model_name="fake")
    idx.add(emb.embed([Image.new("RGB", (4, 4), (250, 10, 10))]), ["red-dog"])
    idx.add(emb.embed([Image.new("RGB", (4, 4), (10, 10, 250))]), ["blue-dog"])
    return TestClient(create_app(emb, idx))


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["gallery_dogs"] == 2


def test_search_ranks_matching_dog_first(client):
    r = client.post("/search", files={"file": ("q.png", _png((240, 20, 20)), "image/png")})
    assert r.status_code == 200
    assert r.json()["matches"][0]["dog_id"] == "red-dog"


def test_search_rejects_non_image(client):
    r = client.post("/search", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400


def test_metrics_endpoint_counts_requests_and_scores(client):
    client.post("/search", files={"file": ("q.png", _png((240, 20, 20)), "image/png")})
    client.post("/search", files={"file": ("x.txt", b"nope", "text/plain")})
    text = client.get("/metrics").text
    assert 'petmatch_requests_total{endpoint="/search",status="200"} 1.0' in text
    assert 'petmatch_requests_total{endpoint="/search",status="400"} 1.0' in text
    assert "petmatch_top1_score_count 1.0" in text
    assert "petmatch_gallery_photos 2.0" in text


def test_search_and_feedback_are_logged_for_drift_monitoring(tmp_path):
    emb = FakeEmbedder()
    idx = GalleryIndex(dim=3, model_name="fake")
    idx.add(emb.embed([Image.new("RGB", (4, 4), (250, 10, 10))]), ["red-dog"])
    c = TestClient(create_app(emb, idx, log_dir=tmp_path))

    r = c.post("/search", files={"file": ("q.png", _png((240, 20, 20)), "image/png")}).json()
    fb = c.post("/feedback", json={"query_id": r["query_id"], "correct_dog_id": "red-dog"})
    assert fb.status_code == 200

    queries = [json.loads(line) for line in (tmp_path / "queries.jsonl").read_text().splitlines()]
    feedback = [json.loads(line) for line in (tmp_path / "feedback.jsonl").read_text().splitlines()]
    assert queries[0]["query_id"] == r["query_id"] and queries[0]["matches"] == ["red-dog"]
    assert feedback[0]["correct_dog_id"] == "red-dog"


def test_two_apps_do_not_share_metrics():
    def make():
        emb = FakeEmbedder()
        idx = GalleryIndex(dim=3, model_name="fake")
        idx.add(emb.embed([Image.new("RGB", (4, 4), (250, 10, 10))]), ["d"])
        return TestClient(create_app(emb, idx))

    a, b = make(), make()
    a.post("/search", files={"file": ("q.png", _png((240, 20, 20)), "image/png")})
    assert "petmatch_top1_score_count 1.0" in a.get("/metrics").text
    assert "petmatch_top1_score_count 0.0" in b.get("/metrics").text


def test_add_to_gallery_then_find_it(client):
    client.post(
        "/gallery",
        files={"file": ("g.png", _png((10, 250, 10)), "image/png")},
        data={"dog_id": "green-dog"},
    )
    r = client.post("/search", files={"file": ("q.png", _png((20, 240, 20)), "image/png")})
    assert r.json()["matches"][0]["dog_id"] == "green-dog"
