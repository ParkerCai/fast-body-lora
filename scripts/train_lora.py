#!/usr/bin/env python
"""
Cross-resolution feature distillation with LoRA on the image encoder.

The encoder gets the reduced-size image and is trained (LoRA layers only) to output what
the unchanged encoder outputs for the standard-size image, averaged down to the same grid.
The decoder and pose head are not touched and are not needed during training.

Needs, from cache_features.py:  <feats>/<split>/input.npy  and  <feats>/<split>/target.npy

  python train_lora.py --feats ~/projects/cs5100-out/feats_256 --out_dir ~/projects/cs5100-out/lora_256_r16
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--feats", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=float, default=16.0)
ap.add_argument("--first_block", type=int, default=0, help="Add LoRA from this encoder block on (0 = all 32)")
ap.add_argument("--targets", default="attn.qkv,attn.proj,mlp.w3")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--cos_weight", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--repo", default=os.path.expanduser("~/projects/fast-sam-3d-body"))
args = ap.parse_args()

os.environ.update({"USE_COMPILE": "0", "USE_COMPILE_BACKBONE": "0", "USE_TRT_BACKBONE": "0", "DEBUG_NAN": "0"})
sys.path.insert(0, args.repo)
sys.path.append(str(HERE))
os.chdir(args.repo)

import contextlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from lora import inject, n_params, save_lora
from sam_3d_body import load_sam_3d_body_hf

DEV = "cuda"


def load(split):
    d = Path(os.path.expanduser(args.feats)) / split
    n = json.load(open(d / "meta_inputs.json"))["n"]
    return np.load(d / "input.npy", mmap_mode="r")[:n], np.load(d / "target.npy", mmap_mode="r")[:n]


def batch_of(arr, idx):
    return torch.from_numpy(np.ascontiguousarray(arr[idx])).to(DEV).float()


def main():
    torch.manual_seed(args.seed)
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    with contextlib.redirect_stdout(open(os.devnull, "w")):
        model, _ = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
    enc = model.backbone.float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    targets = tuple(args.targets.split(","))
    wrapped = inject(enc.encoder, args.rank, args.alpha, targets, args.first_block)
    params = [p for m in wrapped.values() for p in (m.A, m.B)]
    for p in params:
        p.requires_grad_(True)
    n_all = sum(p.numel() for p in model.parameters()) - n_params(wrapped)
    print(f"LoRA on {len(wrapped)} layers: {n_params(wrapped):,} trainable parameters "
          f"({100 * n_params(wrapped) / n_all:.2f}% of the model's {n_all:,})")

    tx, tt = load("train")
    vx, vt = load("validation")
    print(f"train frames {len(tx)}, validation frames {len(vx)}, input {tx.shape[1:]}, target {tt.shape[1:]}")

    def encode(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = enc(x, extra_embed=None)
        return (out[-1] if isinstance(out, tuple) else out).float()

    @torch.no_grad()
    def validate(x_all=None, t_all=None, limit=None):
        """Relative error and cosine similarity; defaults to all validation frames."""
        x_all = vx if x_all is None else x_all
        t_all = vt if t_all is None else t_all
        n = len(x_all) if limit is None else min(limit, len(x_all))
        pick = np.linspace(0, len(x_all) - 1, n).round().astype(int)
        num = den = 0.0
        cos = []
        for i in range(0, n, 64):
            idx = pick[i:i + 64]
            p, t = encode(batch_of(x_all, idx)), batch_of(t_all, idx)
            num += float((p - t).pow(2).sum())
            den += float(t.pow(2).sum())
            cos.append(F.cosine_similarity(p, t, dim=1).mean(dim=(1, 2)))
        return (num / den) ** 0.5, float(torch.cat(cos).mean())

    rel0, cos0 = validate()
    print(f"before training | val relative error {rel0:.4f} | val cosine {cos0:.4f}")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = (len(tx) + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.1)
    rows, best = [], None
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        order = np.random.default_rng(args.seed * 1000 + epoch).permutation(len(tx))
        total = 0.0
        for i in range(0, len(order), args.batch):
            idx = np.sort(order[i:i + args.batch])
            x, t = batch_of(tx, idx), batch_of(tt, idx)
            p = encode(x)
            loss = F.mse_loss(p, t) + args.cos_weight * (1 - F.cosine_similarity(p, t, dim=1).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        rel, cos = validate()
        mark = ""
        if best is None or rel < best:
            best = rel
            save_lora(wrapped, out_dir / "lora_best.pt", args.rank, args.alpha, targets, args.first_block,
                      epoch=epoch, val_relative_error=rel)
            mark = " *"
        # Same measure on 500 training frames: a large gap to validation means overfitting.
        train_rel, _ = validate(tx, tt, limit=500)
        rows.append({"epoch": epoch, "train_loss": total / len(tx), "train_relative_error": train_rel,
                     "val_relative_error": rel, "val_cosine": cos})
        print(f"epoch {epoch:2d} | train relative error {train_rel:.4f} | val relative error {rel:.4f} | "
              f"val cosine {cos:.4f} | {time.time() - t_start:.0f} s{mark}")

    save_lora(wrapped, out_dir / "lora_last.pt", args.rank, args.alpha, targets, args.first_block, epoch=args.epochs)
    with open(out_dir / "train_log.json", "w") as f:
        json.dump({"args": vars(args), "trainable_params": n_params(wrapped), "model_params": n_all,
                   "before": {"val_relative_error": rel0, "val_cosine": cos0}, "rows": rows,
                   "train_seconds": time.time() - t_start,
                   "peak_train_memory_mb": torch.cuda.max_memory_allocated() / 2**20}, f, indent=2)
    print(f"trained in {time.time() - t_start:.0f} s, peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
