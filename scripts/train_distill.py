#!/usr/bin/env python
"""
Cross-resolution distillation with LoRA on the image encoder, with a choice of targets.

The reduced-size image goes through the encoder (LoRA layers trainable), then through the
frozen decoder and pose head. The loss can pull on any mix of:
  --w_feat   encoder features toward the standard-size features (as train_lora.py)
  --w_kp     3D keypoints (hip-centered) toward the standard-size model's keypoints
  --w_pa     the same after removing rotation, scale and shift (what PA-MPJPE measures)
  --w_tok    the final pose token toward the standard-size model's token
No 3DPW labels are used for training. Validation labels pick the best epoch.

Needs the folders written by cache_distill.py.

  python train_distill.py --train ~/projects/cs5100-out/distill_256/train \
      --val ~/projects/cs5100-out/distill_256/validation --size 256 \
      --w_feat 1 --w_kp 1 --w_pa 1 --out_dir ~/projects/cs5100-out/lora_256_featpose_seed0
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--val", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--size", type=int, required=True)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=float, default=16.0)
ap.add_argument("--first_block", type=int, default=0)
ap.add_argument("--targets", default="attn.qkv,attn.proj,mlp.w3")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--batch", type=int, default=24)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--w_feat", type=float, default=1.0)
ap.add_argument("--cos_weight", type=float, default=0.1)
ap.add_argument("--w_kp", type=float, default=0.0)
ap.add_argument("--w_pa", type=float, default=0.0)
ap.add_argument("--w_tok", type=float, default=0.0)
ap.add_argument("--max_train", type=int, default=-1, help="Use only this many training frames (evenly spaced)")
ap.add_argument("--repo", default=os.path.expanduser("~/projects/fast-sam-3d-body"))
args = ap.parse_args()

os.environ["IMG_SIZE"] = str(args.size)
os.environ.update({
    "USE_COMPILE": "0", "USE_COMPILE_BACKBONE": "0", "USE_TRT_BACKBONE": "0",
    "MHR_USE_CUDA_GRAPH": "0", "LAYER_DTYPE": "fp32", "SKIP_KEYPOINT_PROMPT": "1",
    "KEYPOINT_PROMPT_INTERM_INTERVAL": "999", "BODY_INTERM_PRED_LAYERS": "0,1,2",
    "MHR_NO_CORRECTIVES": "1", "DEBUG_NAN": "0",
})
sys.path.insert(0, args.repo)
sys.path.append(str(HERE))
sys.path.append(str(HERE.parent / "eval"))
os.chdir(args.repo)

import contextlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eval_12joints import GT_IDX, PRED_IDX, evaluate
from lora import inject, n_params, save_lora
from sam_3d_body import load_sam_3d_body_hf

DEV = "cuda"
NULL = open(os.devnull, "w")
BODY_IDX = list(range(0, 21)) + [41, 62] + list(range(63, 70))   # body keypoints, no fingers
HIP_IDX = [9, 10]


class Data:
    def __init__(self, path, limit=-1):
        d = Path(os.path.expanduser(path))
        self.meta = json.load(open(d / "meta.json"))
        n = self.meta["n"]
        self.pick = np.arange(n)
        if 0 < limit < n:
            self.pick = np.linspace(0, n - 1, limit).round().astype(int)
        self.img = np.load(d / "img.npy", mmap_mode="r")
        self.target = np.load(d / "target.npy", mmap_mode="r")
        self.small = dict(np.load(d / "data.npz"))
        self.n = len(self.pick)

    def batch(self, idx):
        """idx: positions in this (possibly shortened) set. Returns the model batch and the targets."""
        rows = np.sort(self.pick[idx])
        img = torch.from_numpy(np.ascontiguousarray(self.img[rows])).to(DEV)
        img = img.float() / 255 if self.meta["img_uint8"] else img.float()
        batch = {"img": img[:, None]}
        for k, v in self.small.items():
            if k.startswith("batch_"):
                batch[k[6:]] = torch.from_numpy(v[rows]).to(DEV).float()
        if self.meta["mask_shape"]:
            batch["mask"] = torch.zeros((len(rows), *self.meta["mask_shape"]), device=DEV)
        get = lambda name: torch.from_numpy(self.small[name][rows]).to(DEV).float()
        tgt = {"feat": torch.from_numpy(np.ascontiguousarray(self.target[rows])).to(DEV).float(),
               "kp": get("teacher_kp"), "tok": get("teacher_token"), "student_kp": get("student_kp"),
               "gt": self.small["gt_joints_3d"][rows], "cam_pose": self.small["cam_pose"][rows]}
        return batch, tgt


class AutocastBackbone(nn.Module):
    """Runs the float32 encoder in mixed precision, so training fits in memory."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x, extra_embed=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.inner(x, extra_embed=extra_embed)


def root_rel(kp):
    return kp - kp[:, HIP_IDX].mean(dim=1, keepdim=True)


def pa_aligned(pred, tgt):
    """pred moved onto tgt with the best rotation, scale and shift. The fit itself gets no gradient."""
    mu_p, mu_t = pred.mean(1, keepdim=True), tgt.mean(1, keepdim=True)
    with torch.no_grad():
        p, t = (pred - mu_p).double(), (tgt - mu_t).double()
        u, s, vh = torch.linalg.svd(p.transpose(1, 2) @ t)
        v, ut = vh.transpose(1, 2), u.transpose(1, 2)
        d = torch.eye(3, dtype=torch.float64, device=pred.device).repeat(len(pred), 1, 1)
        d[:, 2, 2] = torch.sign(torch.det(v @ ut))
        rot = v @ d @ ut
        scale = (s * d.diagonal(dim1=1, dim2=2)).sum(1) / p.pow(2).sum((1, 2))
    return scale[:, None, None].float() * (pred - mu_p) @ rot.transpose(1, 2).float() + mu_t


def main():
    torch.manual_seed(args.seed)
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    with contextlib.redirect_stdout(NULL):
        model, _ = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.backbone.float()
    targets = tuple(args.targets.split(","))
    wrapped = inject(model.backbone.encoder, args.rank, args.alpha, targets, args.first_block)
    params = [p for m in wrapped.values() for p in (m.A, m.B)]
    for p in params:
        p.requires_grad_(True)
    n_all = sum(p.numel() for p in model.parameters()) - n_params(wrapped)
    model.backbone = AutocastBackbone(model.backbone)
    model.backbone_dtype = torch.float32
    print(f"LoRA on {len(wrapped)} layers: {n_params(wrapped):,} trainable parameters "
          f"({100 * n_params(wrapped) / n_all:.2f}% of {n_all:,})")
    print(f"loss weights: features {args.w_feat}, keypoints {args.w_kp}, aligned keypoints {args.w_pa}, "
          f"token {args.w_tok}")

    tokens = []
    model.head_pose.register_forward_hook(lambda m, inp, out: tokens.append(inp[0]))

    def forward(batch):
        """Features (B, C, h, w), keypoints (B, 70, 3) and the final pose token (B, 1024)."""
        tokens.clear()
        with contextlib.redirect_stdout(NULL):
            model._initialize_batch(batch)
            out = model.forward_step(batch, decoder_type="body")
        tok = tokens[-1]
        return out["image_embeddings"].float(), out["mhr"]["pred_keypoints_3d"], tok.reshape(len(tok), -1)

    train = Data(args.train, args.max_train)
    val = Data(args.val)
    print(f"train frames {train.n}, validation frames {val.n}")

    @torch.no_grad()
    def validate():
        num = den = 0.0
        kps, gts, rots, to_teacher, to_saved = [], [], [], [], []
        for i in range(0, val.n, 50):
            batch, tgt = val.batch(np.arange(i, min(i + 50, val.n)))
            feat, kp, _ = forward(batch)
            num += float((feat - tgt["feat"]).pow(2).sum())
            den += float(tgt["feat"].pow(2).sum())
            to_teacher.append((root_rel(kp)[:, BODY_IDX] - root_rel(tgt["kp"])[:, BODY_IDX]).norm(dim=2).mean(1))
            to_saved.append((kp - tgt["student_kp"]).abs().amax(dim=(1, 2)))
            kps.append(kp[:, PRED_IDX].double().cpu().numpy())
            gts.append(tgt["gt"][:, GT_IDX])
            rots.extend(list(tgt["cam_pose"][:, :3, :3]))
        res, _, _ = evaluate(np.concatenate(kps), np.concatenate(gts), rots, False)
        return {"val_feat_rel_error": (num / den) ** 0.5, "val_pa_mpjpe": res["pa_mpjpe"], "val_mpjpe": res["mpjpe"],
                "val_to_teacher_mm": float(torch.cat(to_teacher).mean() * 1000),
                "max_diff_to_saved_mm": float(torch.cat(to_saved).max() * 1000),
                "mean_diff_to_saved_mm": float(torch.cat(to_saved).mean() * 1000)}

    v0 = validate()
    print(f"before training | val PA-MPJPE {v0['val_pa_mpjpe']:.2f} | MPJPE {v0['val_mpjpe']:.2f} | "
          f"to standard-size model {v0['val_to_teacher_mm']:.2f} mm | feature error {v0['val_feat_rel_error']:.4f}")
    print(f"check against the saved reduced-size predictions: mean {v0['mean_diff_to_saved_mm']:.2f} mm, "
          f"max {v0['max_diff_to_saved_mm']:.2f} mm (mixed precision differs slightly from the pipeline)")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = (train.n + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.1)
    save = lambda name, **extra: save_lora(wrapped, out_dir / name, args.rank, args.alpha, targets,
                                           args.first_block, **extra)
    rows, best = [dict(epoch=0, **v0)], None
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats()
    use_pose = args.w_kp > 0 or args.w_pa > 0 or args.w_tok > 0
    for epoch in range(1, args.epochs + 1):
        order = np.random.default_rng(args.seed * 1000 + epoch).permutation(train.n)
        sums = np.zeros(5)
        for i in range(0, train.n, args.batch):
            idx = order[i:i + args.batch]
            batch, tgt = train.batch(idx)
            feat, kp, tok = forward(batch)
            l_feat = F.mse_loss(feat, tgt["feat"]) + args.cos_weight * (
                1 - F.cosine_similarity(feat, tgt["feat"], dim=1).mean())
            l_kp = (root_rel(kp)[:, BODY_IDX] - root_rel(tgt["kp"])[:, BODY_IDX]).abs().mean()
            l_pa = (pa_aligned(kp[:, PRED_IDX], tgt["kp"][:, PRED_IDX]) - tgt["kp"][:, PRED_IDX]).abs().mean()
            l_tok = F.mse_loss(tok, tgt["tok"])
            loss = args.w_feat * l_feat
            if use_pose:
                loss = loss + args.w_kp * l_kp + args.w_pa * l_pa + args.w_tok * l_tok
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            sums += np.array([loss.item(), l_feat.item(), l_kp.item(), l_pa.item(), l_tok.item()]) * len(idx)
        v = validate()
        m = sums / train.n
        score = v["val_pa_mpjpe"] + v["val_mpjpe"]
        mark = ""
        if best is None or score < best:
            best = score
            save("lora_best.pt", epoch=epoch, **v)
            mark = " *"
        rows.append(dict(epoch=epoch, train_loss=m[0], train_feat=m[1], train_kp_l1_mm=m[2] * 1000,
                         train_pa_l1_mm=m[3] * 1000, train_tok_mse=m[4], **v))
        print(f"epoch {epoch:2d} | train: feat {m[1]:.4f}, kp {m[2] * 1000:.1f} mm, aligned {m[3] * 1000:.1f} mm, "
              f"tok {m[4]:.4f} | val PA-MPJPE {v['val_pa_mpjpe']:.2f} | MPJPE {v['val_mpjpe']:.2f} | "
              f"feature error {v['val_feat_rel_error']:.4f} | {time.time() - t_start:.0f} s{mark}")

    save("lora_last.pt", epoch=args.epochs)
    with open(out_dir / "train_log.json", "w") as f:
        json.dump({"args": vars(args), "trainable_params": n_params(wrapped), "model_params": n_all,
                   "rows": rows, "train_seconds": time.time() - t_start,
                   "peak_train_memory_mb": torch.cuda.max_memory_allocated() / 2**20}, f, indent=2)
    print(f"trained in {time.time() - t_start:.0f} s, peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
