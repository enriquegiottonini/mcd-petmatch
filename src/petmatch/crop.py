"""Zero-shot dog / dog-face cropper (Grounding DINO), applied before embedding.

Photos in the wild show the dog small, off-centre or among people, so the embedding ends up
describing the background. Cropping to the dog (or its face) puts the model's attention on the
animal. No detector training is needed: Grounding DINO finds boxes from a text prompt.

Run as:  python -m petmatch.crop --target head|dog [--limit N] [--out DIR]
Needs the `ml` extra.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from petmatch.config import ROOT, load_params, paths
from petmatch.evalsets import first_dogs, load_eval_sets

Box = tuple[float, float, float, float]


def square_crop_box(
    box: Box, size: tuple[int, int], margin: float = 0.15
) -> tuple[int, int, int, int]:
    """Grow a detection box to a square with `margin` of context on each side, then shift it
    inside the image. The square side is capped at the shorter image dimension."""
    w, h = size
    x0, y0, x1, y1 = box
    side = min(max(x1 - x0, y1 - y0) * (1 + 2 * margin), w, h)
    left = min(max((x0 + x1) / 2 - side / 2, 0), w - side)
    top = min(max((y0 + y1) / 2 - side / 2, 0), h - side)
    return round(left), round(top), round(left + side), round(top + side)


class Detector(Protocol):
    def best_box(self, img: Image.Image) -> tuple[Box, float] | None:
        """Highest-scoring (box, score) in pixel coordinates, or None if nothing is found."""
        ...


def crop_image(
    img: Image.Image, detector: Detector, margin: float = 0.15, hit="lookup"
) -> tuple[Image.Image, dict]:
    """Return (cropped image, info). If nothing is detected the original image is returned,
    so downstream code always has a photo; `info["found"]` records what happened.
    `hit` lets a caller pass an already computed detection (batched runs)."""
    if isinstance(hit, str):
        hit = detector.best_box(img)
    if hit is None:
        return img, {"found": False}
    box, score = hit
    w, h = img.size
    crop_box = square_crop_box(box, img.size, margin)
    area = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
    return img.crop(crop_box), {"found": True, "score": float(score), "area_frac": float(area)}


class GroundingDinoDetector:
    def __init__(
        self,
        model_name: str,
        prompt: str,
        threshold: float = 0.3,
        text_threshold: float = 0.25,
        device: str = "auto",
    ):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        from petmatch.model import pick_device

        self.prompt = prompt.lower().strip()
        if not self.prompt.endswith("."):
            self.prompt += "."  # Grounding DINO expects each phrase to end with a period
        self.threshold, self.text_threshold = threshold, text_threshold
        self.device = pick_device(device)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name)
        self.model = self.model.to(self.device).eval()

    def best_boxes(self, imgs: list[Image.Image]) -> list[tuple[Box, float] | None]:
        """Detect in a batch of images (padded together); one best (box, score) per image."""
        import torch

        imgs = [im.convert("RGB") for im in imgs]
        inputs = self.processor(
            images=imgs, text=[self.prompt] * len(imgs), padding=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.threshold,
            text_threshold=self.text_threshold,
            target_sizes=[im.size[::-1] for im in imgs],
        )
        hits = []
        for res in results:
            if len(res["scores"]) == 0:
                hits.append(None)
                continue
            best = int(res["scores"].argmax())
            hits.append((tuple(float(v) for v in res["boxes"][best]), float(res["scores"][best])))
        return hits

    def best_box(self, img: Image.Image) -> tuple[Box, float] | None:
        return self.best_boxes([img])[0]


def run(
    params: dict,
    target: str,
    limit: int | None,
    out_dir: Path | None,
    trial_dogs: int | None = None,
) -> dict:
    c = params["crop"]
    p = paths(params)
    files, labels = load_eval_sets(params, names=["petfinder"])["petfinder"]
    if trial_dogs:
        files, labels = first_dogs(files, labels, trial_dogs)
    if limit:
        files = files[:limit]
    out_dir = out_dir or p["crops"] / target
    detector = GroundingDinoDetector(
        c["model"], c["prompts"][target], c["threshold"], c["text_threshold"]
    )

    infos, t0, bs = [], time.time(), c["batch_size"]
    for start in range(0, len(files), bs):
        chunk = files[start : start + bs]
        imgs = [Image.open(f).convert("RGB") for f in chunk]
        for f, img, hit in zip(chunk, imgs, detector.best_boxes(imgs), strict=True):
            cropped, info = crop_image(img, detector, c["margin"], hit=hit)
            dest = out_dir / f.relative_to(p["petfinder"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(dest, quality=95)
            infos.append(info)
        if len(infos) % 200 < bs:
            print(f"  {len(infos)}/{len(files)} ({(time.time() - t0) / len(infos):.2f}s/img)",
                  flush=True)

    found = [i for i in infos if i["found"]]
    stats = {
        "target": target,
        "prompt": c["prompts"][target],
        "n_images": len(infos),
        "detection_rate": round(len(found) / len(infos), 4),
        "mean_score": round(float(np.mean([i["score"] for i in found])), 4) if found else None,
        "mean_box_area_frac": round(float(np.mean([i["area_frac"] for i in found])), 4)
        if found
        else None,
        "seconds_per_image": round((time.time() - t0) / len(infos), 3),
    }
    print(json.dumps(stats, indent=2))
    return stats


def apply_boxes(params: dict, target: str) -> dict:
    """Write cropped copies of every PetFinder photo from the stored boxes (no GPU needed)."""
    p = paths(params)
    boxes = json.loads((p["boxes"] / f"petfinder_{target}.json").read_text())
    margin = params["crop"]["margin"]
    n_found = 0
    for rel, rec in boxes.items():
        hit = (tuple(rec["box"]), rec["score"]) if rec["found"] else None
        cropped, info = crop_image(Image.open(p["petfinder"] / rel).convert("RGB"), None,
                                   margin, hit=hit)
        dest = p["crops"] / target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        cropped.save(dest, quality=95)
        n_found += info["found"]
    print(f"cropped {len(boxes)} photos ({n_found} with a detection) -> {p['crops'] / target}")
    return {"n_photos": len(boxes), "n_found": n_found}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="crop every PetFinder photo from boxes/petfinder_<target>.json")
    ap.add_argument("--target", choices=["head", "dog"], required=True)
    ap.add_argument("--limit", type=int, help="only the first N images (quick looks)")
    ap.add_argument("--first-dogs", type=int, help="trial: only all photos of the first N dogs")
    ap.add_argument("--out", help="output folder (default: data/interim/petfinder_crops/<target>)")
    args = ap.parse_args()
    params = load_params()
    if args.apply:
        apply_boxes(params, args.target)
        return
    out = Path(args.out) if args.out else None
    stats = run(params, args.target, args.limit, out, args.first_dogs)
    if not args.limit:  # quick looks leave no tracked report
        suffix = "_trial" if args.first_dogs else ""
        report = ROOT / params["data"]["reports_dir"] / f"crop_{args.target}{suffix}.json"
        report.write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
