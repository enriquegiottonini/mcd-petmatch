"""Image perturbations that imitate real lost-dog photos (dim light, noise, blur, ...).

Used for the robustness table in evaluation and for the live demo. Deterministic given a seed.
"""

from __future__ import annotations

import io
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _to_image(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def low_light(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Dim the image with a gamma curve (shadows get crushed, like evening photos)."""
    arr = (_to_array(img) / 255.0) ** 2.2 * 255.0 * 0.7
    return _to_image(arr)


def bright(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Overexposed midday sun."""
    return ImageEnhance.Brightness(img.convert("RGB")).enhance(1.8)


def noise(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Sensor noise, as in a cheap phone camera at night."""
    arr = _to_array(img)
    return _to_image(arr + rng.normal(0.0, 25.0, arr.shape))


def blur(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Motion / focus blur."""
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=3))


def rotate(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Tilted head or camera."""
    angle = float(rng.choice([-25, -15, 15, 25]))
    return img.convert("RGB").rotate(angle, resample=Image.BILINEAR)


def jpeg(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Heavy compression, as when a photo is forwarded through a messaging app."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=12)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


PERTURBATIONS: dict[str, Callable[[Image.Image, np.random.Generator], Image.Image]] = {
    "low_light": low_light,
    "bright": bright,
    "noise": noise,
    "blur": blur,
    "rotate": rotate,
    "jpeg": jpeg,
}


def apply(name: str, img: Image.Image, seed: int = 0) -> Image.Image:
    if name not in PERTURBATIONS:
        raise KeyError(f"unknown perturbation {name!r}; choose from {sorted(PERTURBATIONS)}")
    return PERTURBATIONS[name](img, np.random.default_rng(seed))
