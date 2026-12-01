"""HTTP API. Needs the `serve` extra (and `ml` for the real embedder).

    uvicorn petmatch.serve:build_app --factory --host 0.0.0.0 --port 8000

Endpoints: / (web app: upload a source and a target photo), /compare, /health, /search,
/gallery, /feedback, /metrics (Prometheus).
Every uploaded photo is cropped to the dog's head first (the preprocessing the model was trained
with) unless the app was built without a cropper (CROP=0).
Every search is appended to <log_dir>/queries.jsonl and every outcome report to
<log_dir>/feedback.jsonl; `python -m petmatch.drift` reads both to watch for drift.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel

from petmatch.cropper import Cropper, to_data_url
from petmatch.embed import Embedder
from petmatch.index import GalleryIndex


class Feedback(BaseModel):
    query_id: str
    # the dog that really is the one searched for, or None if it was not among the results
    correct_dog_id: str | None = None


def _read_image(upload: UploadFile) -> Image.Image:
    try:
        return Image.open(io.BytesIO(upload.file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(status_code=400, detail="file is not a readable image") from e


def create_app(
    embedder: Embedder,
    index: GalleryIndex,
    log_dir: Path | None = None,
    images_dir: Path | None = None,
    cropper: Cropper | None = None,
) -> FastAPI:
    app = FastAPI(title="petmatch", version="0.1.0")
    stats = {"searches": 0, "last_top1_score": None}
    lock = threading.Lock()
    infer_lock = threading.Lock()  # one detector/embedder call at a time (CPU models, shared)

    # One registry per app, so creating several apps (tests) never double-registers metrics.
    registry = CollectorRegistry()
    requests_total = Counter(
        "petmatch_requests_total", "HTTP requests", ["endpoint", "status"], registry=registry
    )
    latency = Histogram(
        "petmatch_search_latency_seconds",
        "Time to embed and search",
        buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
        registry=registry,
    )
    top1_score = Histogram(
        "petmatch_top1_score",
        "Cosine similarity of the best match; a shift signals drift",
        buckets=tuple(i / 10 for i in range(1, 11)),
        registry=registry,
    )
    Gauge("petmatch_gallery_photos", "Photos in the gallery", registry=registry).set_function(
        lambda: len(index)
    )
    no_head = Counter(
        "petmatch_head_not_found_total",
        "Uploaded photos where no dog head was detected (the whole photo was used)",
        registry=registry,
    )

    def prepare(upload: UploadFile) -> tuple[Image.Image, dict | None]:
        """Read an upload and crop it to the dog's head (if a cropper is configured)."""
        img = _read_image(upload)
        if cropper is None:
            return img, None
        with infer_lock:
            cropped, info = cropper.crop(img)
        if not info["found"]:
            no_head.inc()
        return cropped, info

    def embed(images: list[Image.Image]):
        with infer_lock:
            return embedder.embed(images)

    images_root = images_dir.resolve() if images_dir and images_dir.is_dir() else None
    if images_root:
        app.mount("/gallery-images", StaticFiles(directory=images_root), name="gallery-images")

    def with_images(matches: list[dict]) -> list[dict]:
        """Add `image_url` (or None) to each match: a link to the photo that matched."""
        for m in matches:
            source, url = m.get("source"), None
            if source and images_root:
                path = (images_root / source).resolve()
                if path.is_file() and images_root in path.parents:  # never leave the folder
                    url = "/gallery-images/" + quote(source)
            m["image_url"] = url
        return matches

    def log(name: str, record: dict) -> None:
        if log_dir is None:
            return
        with lock:
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_dir / name, "a") as f:
                f.write(json.dumps({"ts": time.time(), **record}) + "\n")

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        response = await call_next(request)
        route = request.scope.get("route")
        requests_total.labels(route.path if route else "unmatched", response.status_code).inc()
        return response

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": embedder.name,
            "gallery_photos": len(index),
            "gallery_dogs": len(set(index.dog_ids)),
            **stats,
        }

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/search")
    def search(file: Annotated[UploadFile, File()], k: Annotated[int, Form()] = 5):
        if not 1 <= k <= 50:
            raise HTTPException(status_code=422, detail="k must be between 1 and 50")
        t0 = time.perf_counter()
        img, info = prepare(file)
        matches = with_images(index.search(embed([img])[0], k))
        elapsed = time.perf_counter() - t0

        query_id = uuid.uuid4().hex
        stats["searches"] += 1
        stats["last_top1_score"] = matches[0]["score"] if matches else None
        latency.observe(elapsed)
        if matches:
            top1_score.observe(max(0.0, matches[0]["score"]))
        log(
            "queries.jsonl",
            {
                "query_id": query_id,
                "top1_score": stats["last_top1_score"],
                "matches": [m["dog_id"] for m in matches],
                "latency_ms": round(elapsed * 1000, 1),
            },
        )
        body = {"query_id": query_id, "matches": matches,
                "latency_ms": round(elapsed * 1000, 1)}
        if info is not None:
            body["head_found"] = info["found"]
        return body

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home():
        return (Path(__file__).parent / "static" / "index.html").read_text()

    @app.post("/compare")
    def compare(
        source: Annotated[UploadFile, File()],
        target: Annotated[UploadFile, File()],
        k: Annotated[int, Form()] = 5,
    ):
        """Search with `source` after hiding `target` among the gallery; say whether it was found.

        The target is added for this request only (nothing is stored, logged or remembered),
        so this does not touch the gallery or the drift-monitoring log.
        """
        if not 1 <= k <= 50:
            raise HTTPException(status_code=422, detail="k must be between 1 and 50")
        t0 = time.perf_counter()
        (src_img, src_info), (tgt_img, tgt_info) = prepare(source), prepare(target)
        src_emb, tgt_emb = embed([src_img, tgt_img])
        result = index.rank_with_target(src_emb, tgt_emb, k)
        result["matches"] = with_images(result["matches"])
        body = {**result, "k": k, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        # The two embeddings themselves (unit length), so the page can show what the model sees.
        # The cosine similarity in `target_score` is exactly the dot product of these two lists.
        body["vectors"] = {
            "source": [round(float(x), 4) for x in src_emb],
            "target": [round(float(x), 4) for x in tgt_emb],
        }
        if cropper is not None:  # show what the model actually looked at
            seen = (("source", src_img, src_info), ("target", tgt_img, tgt_info))
            body["crops"] = {
                name: {"head_found": info["found"], "image": to_data_url(img)}
                for name, img, info in seen
            }
        return body

    @app.post("/feedback")
    def feedback(body: Feedback):
        log("feedback.jsonl", body.model_dump())
        return {"status": "recorded"}

    @app.post("/gallery")
    def add_to_gallery(file: Annotated[UploadFile, File()], dog_id: Annotated[str, Form()]):
        img, _ = prepare(file)
        index.add(embed([img]), [dog_id], [file.filename or ""])
        return {"gallery_photos": len(index)}

    return app


def build_app() -> FastAPI:
    """Factory used by uvicorn: loads the model and the gallery named in the environment."""
    from petmatch.config import ROOT, load_params
    from petmatch.embed import make_embedder

    model_cfg = load_params()["model"]
    if os.environ.get("CHECKPOINT_PATH"):  # the Docker image ships the released model
        model_cfg = {**model_cfg, "checkpoint": os.environ["CHECKPOINT_PATH"]}
    embedder = make_embedder(model_cfg)
    gallery = Path(os.environ.get("GALLERY_PATH", "artifacts/gallery.npz"))
    # embedder.name includes the checkpoint digest, so a stale gallery is refused
    index = GalleryIndex.load(gallery, expected_model=embedder.name)
    images = Path(os.environ.get("GALLERY_IMAGES_DIR", ROOT / "models" / "gallery_images"))
    cropper = None
    if os.environ.get("CROP", "1") != "0":  # CROP=0: serve without the head detector
        from petmatch.cropper import build_head_cropper

        cropper = build_head_cropper(load_params())
    return create_app(embedder, index, Path(os.environ.get("LOG_DIR", "logs")), images, cropper)
