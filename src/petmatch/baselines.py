"""A non-learned baseline: colour histograms.

If the learned model cannot beat "do the two photos have similar colours", it has learned
nothing useful. The class follows the same Embedder protocol as HFEmbedder.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from petmatch.metrics import l2_normalize


class ColorHistEmbedder:
    name = "color-hist"

    def __init__(self, bins: int = 8, size: int = 64):
        self.bins = bins
        self.size = size

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        feats = []
        for im in images:
            a = np.asarray(im.convert("RGB").resize((self.size, self.size)), dtype=np.int64)
            q = a * self.bins // 256                       # quantise each channel to `bins` levels
            code = q[..., 0] * self.bins**2 + q[..., 1] * self.bins + q[..., 2]
            hist = np.bincount(code.ravel(), minlength=self.bins**3).astype(np.float64)
            # Hellinger map: cosine similarity then approximates histogram overlap
            feats.append(np.sqrt(hist / hist.sum()))
        return l2_normalize(np.asarray(feats))
