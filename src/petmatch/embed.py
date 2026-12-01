"""Image -> embedding. The backbone is pretrained; fine-tuning comes later.

Run as:  python -m petmatch.embed     (embeds every dataset image, writes artifacts/embeddings.npz)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
from PIL import Image

from petmatch.config import load_params, paths
from petmatch.data import list_images
from petmatch.metrics import l2_normalize


class Embedder(Protocol):
    name: str

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        """Return an (n, dim) array of L2-normalised embeddings."""
        ...


class HFEmbedder:
    """Hugging Face vision backbone (default: DINOv2-small). Needs the `ml` extra."""

    def __init__(self, name: str, batch_size: int = 32, device: str = "auto"):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.name = name
        self.batch_size = batch_size
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        import torch

        chunks = []
        for i in range(0, len(images), self.batch_size):
            batch = [im.convert("RGB") for im in images[i : i + self.batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.model(**inputs).last_hidden_state
            # CLS token + mean of patch tokens
            feats = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1)
            chunks.append(feats.float().cpu().numpy())
        return l2_normalize(np.concatenate(chunks))


def make_embedder(model_cfg: dict) -> Embedder:
    """Build the embedder named in params (or the colour-histogram baseline)."""
    if model_cfg["name"] == "color-hist":
        from petmatch.baselines import ColorHistEmbedder

        return ColorHistEmbedder()
    return HFEmbedder(model_cfg["name"], model_cfg["batch_size"], model_cfg["device"])


def embed_paths(
    embedder: Embedder,
    image_paths: list,
    batch: int = 256,
    transform: Callable[[Image.Image, int], Image.Image] | None = None,
) -> np.ndarray:
    """Embed image files in chunks (so large sets never sit in memory as PIL images).

    `transform(img, global_index)` is applied before embedding, e.g. a perturbation.
    """
    out = []
    for i in range(0, len(image_paths), batch):
        imgs = []
        for j, path in enumerate(image_paths[i : i + batch], start=i):
            img = Image.open(path).convert("RGB")
            imgs.append(transform(img, j) if transform else img)
        out.append(embedder.embed(imgs))
    return np.concatenate(out)


def main() -> None:
    params = load_params()
    p = paths(params)
    m = params["model"]
    image_paths, labels = list_images(p["interim"])
    embedder = make_embedder(m)
    embs = embed_paths(embedder, image_paths)
    p["artifacts"].mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        p["artifacts"] / "embeddings.npz",
        embeddings=embs.astype(np.float32),
        labels=np.array(labels),
        paths=np.array([str(x.relative_to(p["interim"])) for x in image_paths]),
        model_name=np.array(m["name"]),
    )
    print(f"embedded {len(image_paths)} images -> dim {embs.shape[1]} with {m['name']}")


if __name__ == "__main__":
    main()
