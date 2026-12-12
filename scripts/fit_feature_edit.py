#!/usr/bin/env python
"""
Fit an edit that turns reduced-size encoder features into the standard-size ones
(averaged down to the same grid). Works on the files from cache_features.py.

  --kind linear   closed form (ridge regression), one matrix shared by all tokens:
                  minimize || S W - T ||^2 + lambda * || W - I ||^2
  --kind conv     small residual network trained with gradient descent

  python fit_feature_edit.py --feats ~/projects/cs5100-out/feats_256 --kind linear \
      --out_dir ~/projects/cs5100-out/edit_256_linear
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_edit import build, save_edit

ap = argparse.ArgumentParser()
ap.add_argument("--feats", required=True, help="Folder holding train/ and validation/")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--kind", default="linear", choices=["linear", "conv"])
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--hidden", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
DEV = "cuda"
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]


def load(split):
    d = Path(os.path.expanduser(args.feats)) / split
    n = json.load(open(d / "meta.json"))["n"]
    s = np.load(d / "student.npy", mmap_mode="r")[:n]
    t = np.load(d / "target.npy", mmap_mode="r")[:n]
    return s, t


def to_gpu(a, i, j):
    return torch.from_numpy(np.ascontiguousarray(a[i:j])).to(DEV).float()


@torch.no_grad()
def val_error(module, vs, vt):
    """Relative error and cosine similarity between edited student features and the target."""
    num = den = 0.0
    cos = []
    for i in range(0, len(vs), 64):
        s, t = to_gpu(vs, i, i + 64), to_gpu(vt, i, i + 64)
        p = module(s) if module is not None else s
        num += float((p - t).pow(2).sum())
        den += float(t.pow(2).sum())
        cos.append(F.cosine_similarity(p, t, dim=1).mean(dim=(1, 2)))
    return (num / den) ** 0.5, float(torch.cat(cos).mean())


def fit_linear(ts, tt, vs, vt, out_dir):
    C = ts.shape[1]
    gram = torch.zeros(C + 1, C + 1, device=DEV, dtype=torch.float64)
    rhs = torch.zeros(C + 1, C, device=DEV, dtype=torch.float64)
    for i in range(0, len(ts), 64):
        s = to_gpu(ts, i, i + 64).permute(0, 2, 3, 1).reshape(-1, C).double()
        t = to_gpu(tt, i, i + 64).permute(0, 2, 3, 1).reshape(-1, C).double()
        s1 = torch.cat([s, torch.ones(len(s), 1, device=DEV, dtype=torch.float64)], dim=1)
        gram += s1.T @ s1
        rhs += s1.T @ (t - s)          # we solve for the change away from "do nothing"
    scale = torch.trace(gram) / (C + 1)
    eye = torch.eye(C + 1, device=DEV, dtype=torch.float64)
    rows = []
    for alpha in ALPHAS:
        delta = torch.linalg.solve(gram + alpha * scale * eye, rhs)       # (C+1, C)
        module = build("linear", C).to(DEV)
        with torch.no_grad():
            module.weight.copy_((torch.eye(C, device=DEV, dtype=torch.float64) + delta[:C]).float())
            module.bias.copy_(delta[C].float())
        rel, cos = val_error(module, vs, vt)
        path = out_dir / f"linear_alpha{alpha:g}.pt"
        save_edit(module, path, "linear", C, alpha=alpha)
        rows.append({"alpha": alpha, "val_relative_error": rel, "val_cosine": cos, "file": path.name})
        print(f"lambda x{alpha:<6g} | val relative error {rel:.4f} | val cosine {cos:.4f}")
    return rows


def fit_conv(ts, tt, vs, vt, out_dir):
    torch.manual_seed(args.seed)
    C = ts.shape[1]
    module = build("conv", C, hidden=args.hidden).to(DEV)
    n_params = sum(p.numel() for p in module.parameters())
    print(f"edit network parameters: {n_params:,}")
    opt = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(ts) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    rows, best = [], None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        module.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(ts))
        total = 0.0
        for i in range(0, len(order), args.batch):
            idx = np.sort(order[i:i + args.batch])
            s = torch.from_numpy(np.ascontiguousarray(ts[idx])).to(DEV).float()
            t = torch.from_numpy(np.ascontiguousarray(tt[idx])).to(DEV).float()
            p = module(s)
            loss = F.mse_loss(p, t) + 0.1 * (1 - F.cosine_similarity(p, t, dim=1).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        module.eval()
        rel, cos = val_error(module, vs, vt)
        mark = ""
        if best is None or rel < best:
            best = rel
            save_edit(module, out_dir / "conv_best.pt", "conv", C,
                      build_kwargs={"hidden": args.hidden}, epoch=epoch, n_params=n_params)
            mark = " *"
        rows.append({"epoch": epoch, "train_loss": total / len(ts), "val_relative_error": rel, "val_cosine": cos})
        print(f"epoch {epoch:2d} | train loss {total / len(ts):.4f} | val relative error {rel:.4f} | "
              f"val cosine {cos:.4f}{mark}")
    print(f"trained in {time.time() - t0:.0f} s")
    return rows


def main():
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    ts, tt = load("train")
    vs, vt = load("validation")
    print(f"train frames {len(ts)}, validation frames {len(vs)}, feature shape {ts.shape[1:]}")
    rel0, cos0 = val_error(None, vs, vt)
    print(f"before any edit    | val relative error {rel0:.4f} | val cosine {cos0:.4f}")
    rows = fit_linear(ts, tt, vs, vt, out_dir) if args.kind == "linear" else fit_conv(ts, tt, vs, vt, out_dir)
    with open(out_dir / "fit_log.json", "w") as f:
        json.dump({"kind": args.kind, "before": {"val_relative_error": rel0, "val_cosine": cos0},
                   "train_frames": int(len(ts)), "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
