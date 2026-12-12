#!/usr/bin/env python
"""
Head-only cross-resolution distillation for Fast SAM 3D Body.

Works on the files written by infer_3dpw.py. The image encoder and the decoder
stay frozen, so their output (the final pose token) is read from disk instead of
being recomputed. Only a copy of the pose head's small network (head.proj) is trained.

  teacher  = standard-size run: its 3D keypoints are the training targets
  student  = reduced-size run:  its pose tokens are the training inputs

The adapted head replaces the original only at the final decoder layer. The
earlier layers keep the original head, which is why cached tokens stay valid.

Example:
  python train_head.py \
      --student_train ~/projects/cs5100-out/train_384 --teacher_train ~/projects/cs5100-out/train_512 \
      --student_val   ~/projects/cs5100-out/validation_384 --teacher_val ~/projects/cs5100-out/validation_512 \
      --apply test=~/projects/cs5100-out/test_384 \
      --out_dir ~/projects/cs5100-out/adapted_384_seed0
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student_train", required=True)
    ap.add_argument("--teacher_train", required=True)
    ap.add_argument("--student_val", required=True)
    ap.add_argument("--teacher_val", required=True)
    ap.add_argument("--apply", action="append", default=[], metavar="NAME=DIR",
                    help="Reduced-size run to re-predict with the adapted head. Repeatable.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--reg", type=float, default=0.1,
                    help="Weight of the pull toward the original head's output")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train", type=int, default=-1, help="Use only this many training frames")
    ap.add_argument("--repo", default=os.path.expanduser("~/projects/fast-sam-3d-body"))
    ap.add_argument("--model", default="facebook/sam-3d-body-dinov3")
    return ap.parse_args()


args = parse_args()
os.environ.update({
    "USE_COMPILE": "0", "USE_COMPILE_BACKBONE": "0", "USE_TRT_BACKBONE": "0",
    "MHR_USE_CUDA_GRAPH": "0", "LAYER_DTYPE": "fp32", "MHR_NO_CORRECTIVES": "1", "DEBUG_NAN": "0",
})
sys.path.insert(0, args.repo)
sys.path.append(str(HERE.parent / "eval"))
os.chdir(args.repo)

import contextlib
import copy
import json
import time

import numpy as np
import torch

from eval_12joints import GT_IDX, PRED_IDX, procrustes
from sam_3d_body import load_sam_3d_body_hf

# Keypoints used in the loss: body, feet, wrists, elbow and shoulder landmarks, neck.
# Finger keypoints are left out: the body decoder alone does not predict hands well.
BODY_IDX = list(range(0, 21)) + [41, 62] + list(range(63, 70))
HIP_IDX = [9, 10]
DEV = "cuda"


def load_dir(path):
    """Returns {(sequence, frame, person): dict of arrays} for one infer_3dpw.py run."""
    files = sorted((Path(os.path.expanduser(path)) / "samples").glob("*.npz"))
    if not files:
        sys.exit(f"No samples found under {path}")
    out = {}
    for f in files:
        with np.load(f, allow_pickle=False) as d:
            key = (str(d["sequence"]), int(d["frame_idx"]), int(d["person_idx"]))
            out[key] = {
                "token": d["pose_token"].astype(np.float32),
                "gt": d["gt_joints_3d"].astype(np.float64),
                "saved_kp": d["pred_keypoints_3d"].astype(np.float32),
                "file": f,
            }
    return out


def paired(student_dir, teacher_dir, limit=-1, seed=0):
    s, t = load_dir(student_dir), load_dir(teacher_dir)
    keys = sorted(set(s) & set(t))
    if not keys:
        sys.exit(f"{student_dir} and {teacher_dir} share no frames")
    if 0 < limit < len(keys):
        pick = np.random.default_rng(seed).choice(len(keys), limit, replace=False)
        keys = [keys[i] for i in sorted(pick)]
    return {
        "student_tok": torch.from_numpy(np.stack([s[k]["token"] for k in keys])).to(DEV),
        "teacher_tok": torch.from_numpy(np.stack([t[k]["token"] for k in keys])).to(DEV),
        "gt": np.stack([s[k]["gt"] for k in keys]),
        "n": len(keys),
    }


def root_rel(kp):
    return kp - kp[:, HIP_IDX].mean(dim=1, keepdim=True)


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    with contextlib.redirect_stdout(open(os.devnull, "w")):
        model, _ = load_sam_3d_body_hf(args.model)
    model.float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    head = model.head_pose
    orig_proj = head.proj
    new_proj = copy.deepcopy(orig_proj)
    for p in new_proj.parameters():
        p.requires_grad_(True)
    n_train_params = sum(p.numel() for p in new_proj.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    print(f"training {n_train_params:,} of {n_all:,} parameters ({100 * n_train_params / n_all:.2f}%)")

    def keypoints(proj, tok):
        """3D keypoints (B, 70, 3) the head gives for these tokens, using the given network."""
        head.proj = proj
        try:
            init = model.init_pose.weight.expand(tok.shape[0], -1)
            return head(tok, init)["pred_keypoints_3d"]
        finally:
            head.proj = orig_proj

    @torch.no_grad()
    def keypoints_all(proj, tok):
        return torch.cat([keypoints(proj, tok[i:i + 256]) for i in range(0, len(tok), 256)])

    train = paired(args.student_train, args.teacher_train, args.max_train, args.seed)
    val = paired(args.student_val, args.teacher_val)
    print(f"train frames: {train['n']} | validation frames: {val['n']}")

    train_target = root_rel(keypoints_all(orig_proj, train["teacher_tok"]))[:, BODY_IDX]
    val_teacher_kp = keypoints_all(orig_proj, val["teacher_tok"])
    with torch.no_grad():
        train_orig_out = torch.cat(
            [orig_proj(train["student_tok"][i:i + 1024]) for i in range(0, train["n"], 1024)]
        )

    def pa_mpjpe_vs_gt(kp):
        aligned, _, _ = procrustes(kp[:, PRED_IDX].double().cpu().numpy(), val["gt"][:, GT_IDX])
        return float(np.linalg.norm(aligned - val["gt"][:, GT_IDX], axis=2).mean() * 1000)

    def validate(proj):
        kp = keypoints_all(proj, val["student_tok"])
        to_teacher = (root_rel(kp)[:, BODY_IDX] - root_rel(val_teacher_kp)[:, BODY_IDX]).norm(dim=2).mean()
        return pa_mpjpe_vs_gt(kp), float(to_teacher * 1000)

    teacher_pa = pa_mpjpe_vs_gt(val_teacher_kp)
    before_pa, before_gap = validate(orig_proj)
    print(f"validation PA-MPJPE (12 joints): teacher {teacher_pa:.2f} mm | student before {before_pa:.2f} mm")
    print(f"student-to-teacher distance before: {before_gap:.2f} mm")

    opt = torch.optim.AdamW(new_proj.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    history = [{"epoch": 0, "val_pa_mpjpe": before_pa, "val_to_teacher_mm": before_gap}]
    best = {"epoch": 0, "val_pa_mpjpe": before_pa, "state": copy.deepcopy(orig_proj.state_dict())}
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(train["n"], device=DEV)
        sums = np.zeros(2)
        for i in range(0, train["n"], args.batch):
            idx = order[i:i + args.batch]
            tok = train["student_tok"][idx]
            head.proj = new_proj
            try:
                with torch.enable_grad():
                    raw = new_proj(tok)
                    init = model.init_pose.weight.expand(tok.shape[0], -1)
                    kp = head(tok, init)["pred_keypoints_3d"]
                    kp_loss = (root_rel(kp)[:, BODY_IDX] - train_target[idx]).abs().mean()
                    reg_loss = (raw - train_orig_out[idx]).pow(2).mean()
                    loss = kp_loss + args.reg * reg_loss
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            finally:
                head.proj = orig_proj
            sums += np.array([kp_loss.item(), reg_loss.item()]) * len(idx)
        sched.step()
        pa, gap = validate(new_proj)
        history.append({
            "epoch": epoch, "train_kp_l1_mm": sums[0] / train["n"] * 1000,
            "train_reg": sums[1] / train["n"], "val_pa_mpjpe": pa, "val_to_teacher_mm": gap,
        })
        mark = ""
        if pa < best["val_pa_mpjpe"]:
            best = {"epoch": epoch, "val_pa_mpjpe": pa, "state": copy.deepcopy(new_proj.state_dict())}
            mark = " *"
        print(f"epoch {epoch:3d} | train L1 {sums[0] / train['n'] * 1000:6.2f} mm | "
              f"val PA-MPJPE {pa:6.2f} mm | val to teacher {gap:6.2f} mm{mark}")

    train_seconds = time.time() - t_start
    new_proj.load_state_dict(best["state"])
    torch.save(best["state"], out_dir / "head_proj.pt")
    summary = {
        "args": vars(args), "train_frames": train["n"], "val_frames": val["n"],
        "trainable_params": n_train_params, "total_params": n_all,
        "val_pa_mpjpe_teacher": teacher_pa, "val_pa_mpjpe_before": before_pa,
        "val_pa_mpjpe_best": best["val_pa_mpjpe"], "best_epoch": best["epoch"],
        "train_seconds": train_seconds, "history": history,
    }
    with open(out_dir / "train_log.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"best epoch {best['epoch']}: val PA-MPJPE {best['val_pa_mpjpe']:.2f} mm "
          f"(before {before_pa:.2f}, teacher {teacher_pa:.2f}); trained in {train_seconds:.0f} s")

    # Re-predict the requested reduced-size runs with the adapted head.
    for item in args.apply:
        name, path = item.split("=", 1)
        data = load_dir(path)
        keys = sorted(data)
        tok = torch.from_numpy(np.stack([data[k]["token"] for k in keys])).to(DEV)
        saved = np.stack([data[k]["saved_kp"] for k in keys])
        orig_kp = keypoints_all(orig_proj, tok).cpu().numpy()
        new_kp = keypoints_all(new_proj, tok).cpu().numpy()
        # infer_3dpw.py may store keypoints with y and z flipped relative to the head's output.
        signs = [np.array([1.0, 1.0, 1.0], dtype=np.float32), np.array([1.0, -1.0, -1.0], dtype=np.float32)]
        errs = [np.abs(orig_kp * s - saved).max() for s in signs]
        sign = signs[int(np.argmin(errs))]
        if min(errs) > 1e-3:
            print(f"WARNING [{name}]: cached tokens reproduce the saved keypoints only to {min(errs) * 1000:.2f} mm")
        dest = out_dir / name / "samples"
        dest.mkdir(parents=True, exist_ok=True)
        for k, kp in zip(keys, new_kp * sign):
            with np.load(data[k]["file"], allow_pickle=False) as d:
                fields = {n: d[n] for n in d.files}
            fields["pred_keypoints_3d"] = kp
            np.savez(dest / data[k]["file"].name, **fields)
        print(f"wrote {len(keys)} adapted predictions to {dest}")


if __name__ == "__main__":
    main()
