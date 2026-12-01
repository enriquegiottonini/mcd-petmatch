from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from petmatch.crop import crop_image, square_crop_box
from petmatch.evalsets import map_to_crops


# --- geometry -----------------------------------------------------------------------------
def test_box_becomes_a_square_with_margin_around_the_centre():
    # a 100x50 box centred at (200, 150) in a big image, margin 0.1 -> side 100 * 1.2 = 120
    left, top, right, bottom = square_crop_box((150, 125, 250, 175), (1000, 1000), margin=0.1)
    assert right - left == bottom - top == 120
    assert (left + right) / 2 == 200 and (top + bottom) / 2 == 150


def test_crop_is_shifted_inside_the_image_instead_of_clipped():
    left, top, right, bottom = square_crop_box((0, 0, 40, 40), (300, 200), margin=0.5)
    assert (left, top) == (0, 0) and right - left == bottom - top == 80
    left, top, right, bottom = square_crop_box((260, 160, 300, 200), (300, 200), margin=0.5)
    assert right == 300 and bottom == 200 and right - left == bottom - top == 80


def test_side_never_exceeds_the_shorter_image_side():
    box = (0, 0, 300, 200)  # whole image
    left, top, right, bottom = square_crop_box(box, (300, 200), margin=0.3)
    assert right - left == bottom - top == 200
    assert 0 <= left and right <= 300 and 0 <= top and bottom <= 200


# --- crop_image with a stub detector --------------------------------------------------------
class Stub:
    def __init__(self, hit):
        self.hit = hit

    def best_box(self, img):
        return self.hit


def test_crop_image_crops_when_found_and_reports_stats():
    img = Image.fromarray(np.zeros((200, 300, 3), dtype=np.uint8))
    out, info = crop_image(img, Stub(((100, 50, 200, 150), 0.8)), margin=0.0)
    assert out.size == (100, 100)
    assert info["found"] and info["score"] == pytest.approx(0.8)
    assert info["area_frac"] == pytest.approx(100 * 100 / (300 * 200))


def test_crop_image_falls_back_to_the_original_when_nothing_is_found():
    img = Image.new("RGB", (30, 20))
    out, info = crop_image(img, Stub(None))
    assert out is img and info == {"found": False}


# --- eval set mapping -----------------------------------------------------------------------
def test_map_to_crops_mirrors_the_source_layout():
    src, crops = Path("/d/petfinder"), Path("/d/crops")
    files = [src / "train_images/a-1.jpg", src / "train_images/b-2.jpg"]
    assert map_to_crops(files, src, crops, "face") == [
        crops / "face/train_images/a-1.jpg",
        crops / "face/train_images/b-2.jpg",
    ]


def test_first_dogs_keeps_whole_dogs_in_order_of_appearance():
    from petmatch.evalsets import first_dogs

    labels = np.array(["b", "b", "b", "a", "a", "c", "c", "c"])
    files = [Path(f"{i}.jpg") for i in range(len(labels))]
    kept_files, kept_labels = first_dogs(files, labels, 2)
    assert list(kept_labels) == ["b", "b", "b", "a", "a"]      # b then a; c is dropped
    assert kept_files == files[:5]
    assert len(first_dogs(files, labels, 99)[0]) == len(files)
