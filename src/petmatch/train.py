"""Fine-tune the last blocks of DINOv2 with an ArcFace loss on DogFaceNet identities.

Model selection uses a validation set of dogs carved out of the *training* dogs, so the
DogFaceNet held-out dogs and PetFinder stay untouched for the final evaluation.

Run as:  python -m petmatch.train [--epochs N] [--max-steps N] [--out PATH] [--metrics-out PATH]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from petmatch import perturb
from petmatch.config import ROOT, load_params, paths
from petmatch.data import list_images
from petmatch.metrics import retrieval_metrics
from petmatch.model import EmbeddingNet, embed_images, pick_device, save_checkpoint
from petmatch.splits import split_val


class ArcFace(torch.nn.Module):
    """Additive angular margin softmax: pulls each embedding toward its dog's class centre
    and keeps a margin to the other dogs, which is what makes embeddings good for retrieval."""

    def __init__(self, dim: int, n_classes: int, scale: float = 30.0, margin: float = 0.3):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.scale, self.margin = scale, margin
        self.cos_m, self.sin_m = math.cos(margin), math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cos = emb @ F.normalize(self.weight, dim=1).T
        cos_t = cos.gather(1, labels[:, None]).clamp(-1 + 1e-7, 1 - 1e-7)
        sin_t = torch.sqrt(1.0 - cos_t**2)
        phi = cos_t * self.cos_m - sin_t * self.sin_m          # cos(theta + margin)
        phi = torch.where(cos_t > self.th, phi, cos_t - self.mm)  # keep it monotone past pi
        logits = cos.scatter(1, labels[:, None], phi) * self.scale
        return F.cross_entropy(logits, labels)


def augment(img: Image.Image, rng: np.random.Generator, p_perturb: float) -> Image.Image:
    """Random mirror, plus one of the evaluation perturbations with probability p_perturb."""
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    if rng.random() < p_perturb:
        names = sorted(perturb.PERTURBATIONS)
        img = perturb.apply(names[int(rng.integers(len(names)))], img, int(rng.integers(2**31 - 1)))
    return img


def lr_lambda(total_steps: int, warmup_frac: float):
    warmup = max(1, int(total_steps * warmup_frac))

    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return f


def run(params: dict, epochs: int | None, max_steps: int | None, out, metrics_out) -> dict:
    from transformers import AutoImageProcessor, AutoModel

    t, m = params["train"], params["model"]
    epochs = epochs or t["epochs"]
    torch.manual_seed(t["seed"])
    rng = np.random.default_rng(t["seed"])
    device = pick_device(m["device"])

    p = paths(params)
    files, labels = list_images(p["interim"])
    labels = np.asarray(labels)
    split = json.loads((p["processed"] / "split.json").read_text())
    train_ids, val_ids = split_val(split["train"], t["val_frac"], t["seed"])
    tr_idx = np.flatnonzero(np.isin(labels, train_ids))
    va_idx = np.flatnonzero(np.isin(labels, val_ids))
    class_of = {d: i for i, d in enumerate(train_ids)}
    y_all = np.array([class_of.get(lab, -1) for lab in labels])
    print(f"device={device} train: {len(tr_idx)} photos / {len(train_ids)} dogs; "
          f"val: {len(va_idx)} photos / {len(val_ids)} dogs", flush=True)

    processor = AutoImageProcessor.from_pretrained(m["name"])
    net = EmbeddingNet(AutoModel.from_pretrained(m["name"]), t["unfrozen_blocks"], t["emb_dim"])
    net = net.to(device)
    arc = ArcFace(net.out_dim, len(train_ids), t["arcface_scale"], t["arcface_margin"]).to(device)

    backbone_params = [
        q for n, q in net.named_parameters() if q.requires_grad and n.startswith("backbone")
    ]
    head_params = list(arc.parameters()) + list(net.proj.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": t["lr_backbone"]},
            {"params": head_params, "lr": t["lr_head"]},
        ],
        weight_decay=t["weight_decay"],
    )
    bs = t["batch_size"]
    steps_per_epoch = len(tr_idx) // bs
    if max_steps:
        steps_per_epoch = min(steps_per_epoch, max_steps)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total_steps, t["warmup_frac"]))

    val_imgs = [Image.open(files[i]).convert("RGB") for i in va_idx]
    val_labels = labels[va_idx]

    def validate() -> dict:
        emb = embed_images(net, processor, device, val_imgs, 64)
        r = retrieval_metrics(emb, val_labels, emb, val_labels, ks=(1, 5), exclude_self=True)
        return {k: round(v, 4) for k, v in r.items() if k != "n_queries"}

    try:
        import mlflow

        mlflow.set_experiment("petmatch")
        run_ctx = mlflow.start_run(run_name=f"train-{m['name'].split('/')[-1]}")
    except ImportError:
        mlflow, run_ctx = None, contextlib.nullcontext()

    with run_ctx:
        if mlflow:
            mlflow.log_params({**{f"train.{k}": v for k, v in t.items()}, "model": m["name"],
                               "train_photos": len(tr_idx), "val_dogs": len(val_ids)})
        # epoch 0 = the pretrained model: the reference every epoch must beat
        history = [{"epoch": 0, "train_loss": None, **validate()}]
        best_map = history[0]["mAP"]
        best_epoch = 0
        save_checkpoint(out, m["name"], net, epoch=0)
        print(f"epoch 0 (pretrained) val: {history[0]}", flush=True)

        t0 = time.time()
        for epoch in range(1, epochs + 1):
            net.train()
            perm = rng.permutation(tr_idx)
            losses = []
            for s in range(steps_per_epoch):
                ids = perm[s * bs : (s + 1) * bs]
                imgs = [
                    augment(Image.open(files[i]).convert("RGB"), rng, t["p_perturb"]) for i in ids
                ]
                pixels = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
                y = torch.as_tensor(y_all[ids], device=device)
                loss = arc(net(pixels), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                losses.append(loss.item())
                if (s + 1) % 20 == 0:
                    print(f"  epoch {epoch} step {s + 1}/{steps_per_epoch} "
                          f"loss {np.mean(losses[-20:]):.3f} ({time.time() - t0:.0f}s)", flush=True)
            val = validate()
            row = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4), **val}
            history.append(row)
            print(f"epoch {epoch} {row}", flush=True)
            if mlflow:
                mlflow.log_metrics(
                    {"train_loss": row["train_loss"], "val_recall_at_1": val["recall@1"],
                     "val_recall_at_5": val["recall@5"], "val_mAP": val["mAP"]},
                    step=epoch,
                )
            if val["mAP"] > best_map:
                best_map, best_epoch = val["mAP"], epoch
                save_checkpoint(out, m["name"], net, epoch=epoch)

        summary = {
            "best_epoch": best_epoch,
            "best_val_mAP": best_map,
            "pretrained_val_mAP": history[0]["mAP"],
            "history": history,
        }
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_out.write_text(json.dumps(summary, indent=2))
        if mlflow:
            mlflow.log_metric("best_epoch", best_epoch)
            mlflow.log_artifact(str(out))
    print(f"best epoch {best_epoch}, val mAP {best_map} "
          f"(pretrained {history[0]['mAP']}); checkpoint: {out}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-steps", type=int, help="cap steps per epoch (smoke tests)")
    ap.add_argument("--out", default="artifacts/model.pt")
    ap.add_argument("--metrics-out", default="reports/train_metrics.json")
    args = ap.parse_args()
    run(load_params(), args.epochs, args.max_steps, ROOT / args.out, ROOT / args.metrics_out)


if __name__ == "__main__":
    main()
