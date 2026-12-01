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


# --- source / target app ------------------------------------------------------------------
def _compare(client, source_color, target_color, k=5):
    return client.post(
        "/compare",
        files={
            "source": ("s.png", _png(source_color), "image/png"),
            "target": ("t.png", _png(target_color), "image/png"),
        },
        data={"k": k},
    )


def test_compare_finds_a_target_that_looks_like_the_source(client):
    r = _compare(client, (240, 20, 20), (240, 20, 20), k=2)
    assert r.status_code == 200
    body = r.json()
    assert body["found"] and body["target_rank"] == 1 and body["k"] == 2
    assert body["matches"][0]["is_target"] and body["candidates"] == 3  # 2 gallery dogs + target


def test_compare_reports_a_miss_and_the_rank_when_the_target_is_another_dog(client):
    body = _compare(client, (240, 20, 20), (10, 10, 250), k=1).json()   # red source, blue target
    assert not body["found"] and body["target_rank"] >= 2
    assert len(body["matches"]) == 1 and not body["matches"][0]["is_target"]


def test_compare_does_not_change_the_gallery_or_the_search_log(tmp_path):
    emb = FakeEmbedder()
    idx = GalleryIndex(dim=3, model_name="fake")
    idx.add(emb.embed([Image.new("RGB", (4, 4), (250, 10, 10))]), ["red-dog"])
    c = TestClient(create_app(emb, idx, log_dir=tmp_path))
    assert _compare(c, (240, 20, 20), (240, 20, 20)).status_code == 200
    assert len(idx) == 1 and "your target" not in idx.dog_ids
    assert not (tmp_path / "queries.jsonl").exists()   # photos and results are not logged


def test_compare_validates_input(client):
    assert _compare(client, (1, 2, 3), (1, 2, 3), k=0).status_code == 422
    png = ("t.png", _png((1, 2, 3)), "image/png")
    bad = client.post("/compare", files={"source": ("s.txt", b"nope", "text/plain"), "target": png})
    assert bad.status_code == 400
    missing_target = client.post("/compare", files={"source": png})
    assert missing_target.status_code == 422


def test_home_page_is_served_and_wired_to_compare(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "Foto de origen" in r.text and "Foto objetivo" in r.text and "/compare" in r.text
    assert '<html lang="es">' in r.text


# --- photos of the found dogs -----------------------------------------------------------------
@pytest.fixture()
def photo_client(tmp_path):
    images = tmp_path / "images"
    (images / "red").mkdir(parents=True)
    (images / "red" / "1.jpg").write_bytes(_png((250, 10, 10)))     # exists
    (tmp_path / "secret.jpg").write_bytes(b"outside the photo folder")
    emb = FakeEmbedder()
    idx = GalleryIndex(dim=3, model_name="fake")
    idx.add(emb.embed([Image.new("RGB", (4, 4), (250, 10, 10))]), ["red-dog"], ["red/1.jpg"])
    blue = emb.embed([Image.new("RGB", (4, 4), (10, 10, 250))])
    idx.add(blue, ["blue-dog"], ["blue/9.jpg"])                      # no such file
    idx.add(emb.embed([Image.new("RGB", (4, 4), (10, 250, 10))]), ["sneaky"], ["../secret.jpg"])
    return TestClient(create_app(emb, idx, images_dir=images))


def test_matches_carry_a_link_to_the_photo_that_exists(photo_client):
    body = _compare(photo_client, (240, 20, 20), (10, 10, 250), k=10).json()
    by_dog = {m["dog_id"]: m for m in body["matches"]}
    assert by_dog["red-dog"]["image_url"] == "/gallery-images/red/1.jpg"
    assert by_dog["blue-dog"]["image_url"] is None                   # file is not there
    assert by_dog["sneaky"]["image_url"] is None                     # points outside the folder
    target = next(m for m in body["matches"] if m["is_target"])
    assert target["image_url"] is None                # the page shows the uploaded photo itself


def test_the_linked_photo_is_downloadable_and_cannot_escape_its_folder(photo_client):
    assert photo_client.get("/gallery-images/red/1.jpg").status_code == 200
    assert photo_client.get("/gallery-images/red/missing.jpg").status_code == 404
    assert photo_client.get("/gallery-images/../secret.jpg").status_code == 404
    assert photo_client.get("/gallery-images/%2e%2e/secret.jpg").status_code == 404


def test_search_results_also_link_their_photos(photo_client):
    r = photo_client.post("/search", files={"file": ("q.png", _png((240, 20, 20)), "image/png")})
    assert r.json()["matches"][0]["image_url"] == "/gallery-images/red/1.jpg"


def test_without_a_photo_folder_results_simply_have_no_links(client):
    body = _compare(client, (240, 20, 20), (240, 20, 20), k=3).json()
    assert all(m["image_url"] is None for m in body["matches"])
    assert client.get("/gallery-images/anything.jpg").status_code == 404


# --- head cropper in front of the model ---------------------------------------------------------
class GreenCropper:
    """Pretend the detector always 'crops' to a green patch, so the embedding visibly comes from
    the crop and not from the uploaded photo. Records how often it was asked."""

    def __init__(self, found=True):
        self.found, self.calls = found, 0

    def crop(self, img):
        self.calls += 1
        return Image.new("RGB", (16, 16), (10, 250, 10)), {"found": self.found}


@pytest.fixture()
def crop_client():
    emb = FakeEmbedder()
    idx = GalleryIndex(dim=3, model_name="fake")
    idx.add(emb.embed([Image.new("RGB", (4, 4), (250, 10, 10))]), ["red-dog"])
    idx.add(emb.embed([Image.new("RGB", (4, 4), (10, 250, 10))]), ["green-dog"])
    cropper = GreenCropper()
    return TestClient(create_app(emb, idx, cropper=cropper)), cropper


def test_search_embeds_the_cropped_photo_not_the_upload(crop_client):
    client, cropper = crop_client
    r = client.post("/search", files={"file": ("q.png", _png((240, 20, 20)), "image/png")}).json()
    assert r["matches"][0]["dog_id"] == "green-dog"    # a red upload, searched as its green crop
    assert r["head_found"] is True and cropper.calls == 1


def test_compare_crops_both_photos_and_returns_what_the_model_saw(crop_client):
    client, cropper = crop_client
    body = _compare(client, (240, 20, 20), (10, 10, 250), k=3).json()
    assert cropper.calls == 2
    # both photos become the same green crop, so the target ties with the green gallery dog
    assert body["found"] and body["target_rank"] <= 2
    for who in ("source", "target"):
        assert body["crops"][who]["head_found"] is True
        assert body["crops"][who]["image"].startswith("data:image/jpeg;base64,")


def test_missing_head_is_reported_and_counted():
    emb = FakeEmbedder()
    idx = GalleryIndex(dim=3, model_name="fake")
    idx.add(emb.embed([Image.new("RGB", (4, 4), (250, 10, 10))]), ["red-dog"])
    client = TestClient(create_app(emb, idx, cropper=GreenCropper(found=False)))
    body = _compare(client, (240, 20, 20), (240, 20, 20)).json()
    assert body["crops"]["source"]["head_found"] is False
    assert "petmatch_head_not_found_total 2.0" in client.get("/metrics").text


def test_gallery_additions_are_cropped_too(crop_client):
    client, cropper = crop_client
    client.post("/gallery", files={"file": ("g.png", _png((250, 0, 0)), "image/png")},
                data={"dog_id": "new-dog"})
    assert cropper.calls == 1 and client.get("/health").json()["gallery_photos"] == 3


def test_without_a_cropper_nothing_is_added_to_responses(client):
    body = _compare(client, (240, 20, 20), (240, 20, 20)).json()
    assert "crops" not in body
    r = client.post("/search", files={"file": ("q.png", _png((240, 20, 20)), "image/png")}).json()
    assert "head_found" not in r


def test_page_loads_nothing_from_the_internet(client):
    """The Docker image runs offline, so the page must be fully self-contained."""
    import re

    html = client.get("/").text
    assert not re.search(r"""(?:src|href|action)\s*=\s*["']\s*(?:https?:)?//""", html)
    assert not re.search(r"url\(\s*[\"']?\s*(?:https?:)?//", html)
    assert "@import" not in html and "<link" not in html


# --- the embeddings, shown in the page -----------------------------------------------------------
def test_compare_returns_both_embeddings_and_their_dot_product_is_the_similarity(client):
    body = _compare(client, (240, 20, 20), (200, 40, 40), k=3).json()
    src, tgt = body["vectors"]["source"], body["vectors"]["target"]
    assert len(src) == len(tgt) == 3                      # the fake embedder is 3-dimensional
    for v in (src, tgt):
        assert abs(sum(x * x for x in v) ** 0.5 - 1.0) < 1e-3          # unit length
    dot = sum(a * b for a, b in zip(src, tgt, strict=True))
    assert abs(dot - body["target_score"]) < 1e-3   # similarity = dot product of the two lists


def test_page_has_the_vector_section(client):
    html = client.get("/").text
    assert "Lo que ve el modelo: el vector" in html and "vectorBox" in html and "/compare" in html


def test_page_can_show_the_complete_vectors(client):
    html = client.get("/").text
    assert "números completos" in html and "fullText" in html and "readOnly" in html


def test_page_puts_the_ranking_first_and_the_technical_details_last(client):
    """The essentials are the search and the ranking; what the model sees goes to the end."""
    html = client.get("/").text
    assert html.index('id="result"') < html.index('id="details"')           # markup order
    render = html[html.index("function render(d)"):html.index("form.addEventListener")]
    assert render.index("result.replaceChildren(...nodes)") < render.index("vectorBox(d)")
    assert render.index("result.replaceChildren(...nodes)") < render.index("d.crops")
