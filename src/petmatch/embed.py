"""Image -> embedding.

Run as:  python -m petmatch.embed     (embeds every dataset image, writes artifacts/embeddings.npz)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from petmatch.config import ROOT, load_params, paths
from petmatch.data import list_images


class Embedder(Protocol):
    name: str

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        """Return an (n, dim) array of L2-normalised embeddings."""
        ...


class HFEmbedder:
    """DINOv2 backbone, optionally with fine-tuned weights from a checkpoint.

    `name` is the pretrained model id; once a checkpoint is loaded, `self.name` becomes
    "<model id>@<checkpoint digest>" so a gallery index built with another version is refused.
    Needs the `ml` extra.
    """

    def __init__(
        self,
        name: str,
        batch_size: int = 32,
        device: str = "auto",
        checkpoint: str | Path | None = None,
    ):
        from transformers import AutoImageProcessor, AutoModel

        from petmatch.model import (
            EmbeddingNet,
            checkpoint_digest,
            load_checkpoint,
            pick_device,
        )

        self.batch_size = batch_size
        self.device = pick_device(device)
        self.processor = AutoImageProcessor.from_pretrained(name)
        backbone = AutoModel.from_pretrained(name)
        if checkpoint:
            ckpt = load_checkpoint(Path(checkpoint))
            if ckpt["base"] != name:
                raise ValueError(f"checkpoint was trained from {ckpt['base']!r}, not {name!r}")
            self.net = EmbeddingNet(backbone, ckpt["unfrozen_blocks"], ckpt["emb_dim"])
            self.net.load_trainable(ckpt["state"])
            self.name = f"{name}@{checkpoint_digest(Path(checkpoint))}"
        else:
            self.net = EmbeddingNet(backbone, 0, None)
            self.name = name
        self.net = self.net.to(self.device).eval()

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        from petmatch.model import embed_images

        return embed_images(self.net, self.processor, self.device, images, self.batch_size)


def make_embedder(model_cfg: dict) -> Embedder:
    """Build the embedder named in params (or the colour-histogram baseline)."""
    if model_cfg["name"] == "color-hist":
        from petmatch.baselines import ColorHistEmbedder

        return ColorHistEmbedder()
    checkpoint = model_cfg.get("checkpoint")
    if checkpoint:
        checkpoint = ROOT / checkpoint
        if not checkpoint.exists():
            raise SystemExit(f"checkpoint {checkpoint} not found; run the train stage first")
    return HFEmbedder(model_cfg["name"], model_cfg["batch_size"], model_cfg["device"], checkpoint)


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
        model_name=np.array(embedder.name),
    )
    print(f"embedded {len(image_paths)} images -> dim {embs.shape[1]} with {embedder.name}")


if __name__ == "__main__":
    main()
