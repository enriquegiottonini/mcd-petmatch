"""The embedding network, shared by training and serving so they can never drift apart.

A frozen pretrained ViT (DINOv2) whose last few blocks (and optionally a linear projection)
are fine-tuned. A checkpoint stores only the trainable tensors, a few MB instead of the
whole backbone; the frozen part is re-created from the pretrained weights by name.

Needs the `ml` extra (torch, transformers).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class EmbeddingNet(torch.nn.Module):
    def __init__(
        self, backbone: torch.nn.Module, unfrozen_blocks: int = 0, emb_dim: int | None = None
    ):
        super().__init__()
        self.backbone = backbone
        self.unfrozen_blocks = unfrozen_blocks
        self.emb_dim = emb_dim
        feat_dim = 2 * backbone.config.hidden_size  # CLS token + mean of patch tokens
        self.proj = torch.nn.Linear(feat_dim, emb_dim) if emb_dim else torch.nn.Identity()
        self.out_dim = emb_dim or feat_dim

        for p in backbone.parameters():
            p.requires_grad = False
        if unfrozen_blocks > 0:
            for block in backbone.encoder.layer[-unfrozen_blocks:]:
                for p in block.parameters():
                    p.requires_grad = True
            for p in backbone.layernorm.parameters():
                p.requires_grad = True

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        h = self.backbone(pixel_values=pixel_values).last_hidden_state
        feats = torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1)
        return torch.nn.functional.normalize(self.proj(feats), dim=1)

    def trainable_state(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, state: dict[str, torch.Tensor]) -> None:
        result = self.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError(f"checkpoint has tensors this model lacks: {result.unexpected_keys}")
        missing_trainable = {n for n, p in self.named_parameters() if p.requires_grad} - set(state)
        if missing_trainable:
            raise ValueError(
                f"checkpoint is missing trainable tensors: {sorted(missing_trainable)}"
            )


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def embed_images(
    net: EmbeddingNet, processor, device: str, images: list[Image.Image], batch_size: int = 32
) -> np.ndarray:
    """L2-normalised embeddings for PIL images, in eval mode and without gradients."""
    was_training = net.training
    net.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i : i + batch_size]]
            pixels = processor(images=batch, return_tensors="pt")["pixel_values"].to(device)
            chunks.append(net(pixels).float().cpu().numpy())
    net.train(was_training)
    return np.concatenate(chunks)


def checkpoint_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def save_checkpoint(path: Path, base: str, net: EmbeddingNet, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "base": base,
            "unfrozen_blocks": net.unfrozen_blocks,
            "emb_dim": net.emb_dim,
            "state": net.trainable_state(),
            **extra,
        },
        path,
    )


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)
