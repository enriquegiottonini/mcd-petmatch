import numpy as np
from PIL import Image

from petmatch.e2e import evaluate_e2e


class MeanColorEmbedder:
    name = "fake"

    def embed(self, images):
        v = np.array(
            [np.asarray(im.convert("RGB"), dtype=np.float32).mean(axis=(0, 1)) for im in images]
        )
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class DimBlindCropper:
    """Finds a head in normal photos but fails on dark ones (like a detector on a dim photo)."""

    def crop(self, img):
        found = np.asarray(img, dtype=np.float32).mean() > 60
        return img, {"found": bool(found)}


def _photos(tmp_path):
    files, labels = [], []
    for dog, color in {"red": (220, 40, 40), "green": (40, 220, 40), "blue": (40, 40, 220)}.items():
        for k in range(2):
            p = tmp_path / f"{dog}{k}.png"
            Image.new("RGB", (32, 32), color).save(p)
            files.append(p)
            labels.append(dog)
    return files, np.array(labels)


def test_end_to_end_reports_detection_rate_and_both_protocols(tmp_path):
    files, labels = _photos(tmp_path)
    res = evaluate_e2e(MeanColorEmbedder(), DimBlindCropper(), files, files, labels,
                       ["low_light", "blur"], ks=(1,))
    assert set(res) == {"clean", "low_light", "blur"}
    assert res["clean"]["head_found_rate"] == 1.0
    assert res["low_light"]["head_found_rate"] < 1.0        # the detector loses dim photos
    assert res["clean"]["end_to_end"]["recall@1"] == 1.0
    for r in res.values():
        assert {"end_to_end", "perturbed_after_crop", "head_found_rate"} <= set(r)
