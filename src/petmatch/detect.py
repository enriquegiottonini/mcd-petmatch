"""Find the dog's head (or the whole dog) in every PetFinder photo and record the boxes.

Detection is the slow part (about a second per photo on a laptop GPU), so it can be split
into chunks that run in parallel, e.g. as a job array on a cluster. The result is tiny (a
box per photo), so it is committed in boxes/ and the rest of the pipeline never needs a GPU
for it:

    python -m petmatch.detect run   --target head [--chunk I --n-chunks N] [--limit K] [--out DIR]
    python -m petmatch.detect merge --target head [--parts DIR]

`run` is resumable: it writes its chunk file every few hundred photos and skips what is done.
Needs the `ml` extra for `run`; `merge` is plain Python.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from petmatch.config import load_params, paths

CHECKPOINT_EVERY = 200
STALL_SECONDS = 600  # a single photo taking longer than this means a hung GPU: fail fast


def chunk_slice(n_items: int, chunk: int, n_chunks: int) -> tuple[int, int]:
    """Balanced contiguous [start, stop) range of one chunk (chunk sizes differ by at most 1)."""
    if not 0 <= chunk < n_chunks:
        raise ValueError(f"chunk {chunk} is outside 0..{n_chunks - 1}")
    base, extra = divmod(n_items, n_chunks)
    start = chunk * base + min(chunk, extra)
    return start, start + base + (1 if chunk < extra else 0)


def all_photos(params: dict) -> list[str]:
    """Every PetFinder photo (relative to the extracted folder), in a fixed order."""
    index = json.loads((paths(params)["processed"] / "petfinder_index.json").read_text())
    return sorted(set(index["paths"]))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)  # atomic: a killed job never leaves a half-written file


def record(img_size: tuple[int, int], hit) -> dict:
    if hit is None:
        return {"found": False, "box": None, "score": None, "size": list(img_size)}
    box, score = hit
    return {"found": True, "box": [round(v, 1) for v in box], "score": round(score, 4),
            "size": list(img_size)}


def run(params: dict, target: str, chunk: int, n_chunks: int, limit: int | None, out: Path) -> Path:
    from petmatch.crop import GroundingDinoDetector

    p = paths(params)
    photos = all_photos(params)
    start, stop = chunk_slice(len(photos), chunk, n_chunks)
    todo = photos[start:stop][:limit] if limit else photos[start:stop]

    dest = out / f"chunk_{chunk:03d}_of_{n_chunks:03d}.json"
    done: dict[str, dict] = json.loads(dest.read_text()) if dest.exists() else {}
    remaining = [x for x in todo if x not in done]
    print(f"chunk {chunk}/{n_chunks}: photos {start}..{stop} ({len(todo)}), "
          f"{len(done)} already done, {len(remaining)} to go", flush=True)
    if not remaining:
        return dest

    c = params["crop"]
    detector = GroundingDinoDetector(c["model"], c["prompts"][target], c["threshold"],
                                     c["text_threshold"])
    t0 = time.time()
    for n, rel in enumerate(remaining, 1):
        # Watchdog: dump the stack and exit if this photo hangs (seen on a faulty GPU node).
        # Chunks are resumable, so re-submitting loses nothing.
        faulthandler.dump_traceback_later(STALL_SECONDS, exit=True)
        img = Image.open(p["petfinder"] / rel).convert("RGB")
        done[rel] = record(img.size, detector.best_box(img))
        if n % CHECKPOINT_EVERY == 0:
            _write_json(dest, done)
            print(f"  {n}/{len(remaining)} ({(time.time() - t0) / n:.2f}s/photo)", flush=True)
    faulthandler.cancel_dump_traceback_later()
    _write_json(dest, done)
    print(f"done: {len(done)} photos in {time.time() - t0:.0f}s -> {dest}", flush=True)
    return dest


def merge(params: dict, target: str, parts: Path) -> dict:
    """Combine chunk files into boxes/petfinder_<target>.json, insisting on full coverage."""
    merged: dict[str, dict] = {}
    for part in sorted(parts.glob("chunk_*.json")):
        merged.update(json.loads(part.read_text()))
    expected = set(all_photos(params))
    missing, extra = expected - set(merged), set(merged) - expected
    if missing or extra:
        raise SystemExit(f"boxes do not cover the photo list: {len(missing)} missing, "
                         f"{len(extra)} unexpected (found {len(merged)} of {len(expected)})")

    found = [r for r in merged.values() if r["found"]]
    area = [
        (r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1]) / (r["size"][0] * r["size"][1])
        for r in found
    ]
    stats = {
        "target": target,
        "prompt": params["crop"]["prompts"][target],
        "model": params["crop"]["model"],
        "n_photos": len(merged),
        "detection_rate": round(len(found) / len(merged), 4),
        "mean_score": round(float(np.mean([r["score"] for r in found])), 4) if found else None,
        "median_box_area_frac": round(float(np.median(area)), 4) if area else None,
    }
    out = paths(params)["boxes"] / f"petfinder_{target}.json"
    _write_json(out, dict(sorted(merged.items())))
    report = paths(params)["reports"] / f"detect_{target}.json"   # follows the configured root
    report.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2), f"\n-> {out}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "merge"])
    ap.add_argument("--target", choices=["head", "dog"], default="head")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--n-chunks", type=int, default=1)
    ap.add_argument("--limit", type=int, help="only the first K photos of the chunk (tests)")
    ap.add_argument("--out", help="folder for chunk files (default: data/interim/petfinder_boxes)")
    ap.add_argument("--parts", help="folder holding chunk files to merge (default: same as --out)")
    args = ap.parse_args()

    params = load_params()
    default_dir = paths(params)["raw"].parent / "interim" / "petfinder_boxes" / args.target
    if args.command == "run":
        run(params, args.target, args.chunk, args.n_chunks, args.limit,
            Path(args.out) if args.out else default_dir)
    else:
        merge(params, args.target, Path(args.parts or args.out or default_dir))


if __name__ == "__main__":
    main()
