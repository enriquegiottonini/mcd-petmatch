"""HTTP API. Needs the `serve` extra (and `ml` for the real embedder).

    uvicorn petmatch.serve:build_app --factory --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from petmatch.embed import Embedder
from petmatch.index import GalleryIndex


def _read_image(upload: UploadFile) -> Image.Image:
    try:
        return Image.open(io.BytesIO(upload.file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(status_code=400, detail="file is not a readable image") from e


def create_app(embedder: Embedder, index: GalleryIndex) -> FastAPI:
    app = FastAPI(title="petmatch", version="0.1.0")
    stats = {"searches": 0, "last_top1_score": None}

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": embedder.name,
            "gallery_photos": len(index),
            "gallery_dogs": len(set(index.dog_ids)),
            **stats,
        }

    @app.post("/search")
    def search(file: Annotated[UploadFile, File()], k: Annotated[int, Form()] = 5):
        if not 1 <= k <= 50:
            raise HTTPException(status_code=422, detail="k must be between 1 and 50")
        t0 = time.perf_counter()
        emb = embedder.embed([_read_image(file)])[0]
        matches = index.search(emb, k)
        stats["searches"] += 1
        stats["last_top1_score"] = matches[0]["score"] if matches else None
        return {"matches": matches, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

    @app.post("/gallery")
    def add_to_gallery(file: Annotated[UploadFile, File()], dog_id: Annotated[str, Form()]):
        emb = embedder.embed([_read_image(file)])
        index.add(emb, [dog_id], [file.filename or ""])
        return {"gallery_photos": len(index)}

    return app


def build_app() -> FastAPI:
    """Factory used by uvicorn: loads the model and the gallery named in the environment."""
    from petmatch.config import load_params
    from petmatch.embed import make_embedder

    embedder = make_embedder(load_params()["model"])
    gallery = Path(os.environ.get("GALLERY_PATH", "artifacts/gallery.npz"))
    # embedder.name includes the checkpoint digest, so a stale gallery is refused
    return create_app(embedder, GalleryIndex.load(gallery, expected_model=embedder.name))
