"""Crop a query photo to the dog's head before embedding.

The main model was trained on DogFaceNet faces and on PetFinder photos cropped to the dog's
head (boxes/petfinder_head.json), so a photo uploaded to the app gets the same treatment first.
The detector is Grounding DINO (zero-shot, prompted with "a dog head."). If it finds nothing,
the whole photo is used, as it was in training.
"""

from __future__ import annotations

import base64
import io
from typing import Protocol

from PIL import Image

from petmatch.crop import crop_image


class Cropper(Protocol):
    def crop(self, img: Image.Image) -> tuple[Image.Image, dict]:
        """Return (cropped image, info); info["found"] says whether a head was detected."""
        ...


class HeadCropper:
    def __init__(self, detector, margin: float = 0.15):
        self.detector = detector
        self.margin = margin

    def crop(self, img: Image.Image) -> tuple[Image.Image, dict]:
        return crop_image(img.convert("RGB"), self.detector, self.margin)


def build_head_cropper(params: dict, device: str = "auto") -> HeadCropper:
    """The detector from params["crop"]. Needs the `ml` extra and the detector's weights."""
    from petmatch.crop import GroundingDinoDetector

    c = params["crop"]
    detector = GroundingDinoDetector(
        c["model"], c["prompts"]["head"], c["threshold"], c["text_threshold"], device
    )
    return HeadCropper(detector, c["margin"])


def to_data_url(img: Image.Image, size: int = 224) -> str:
    """A small JPEG as a data: URL, so the page can show what the model actually saw."""
    thumb = img.convert("RGB")
    thumb.thumbnail((size, size))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
