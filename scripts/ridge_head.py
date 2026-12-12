#!/usr/bin/env python
"""
Closed-form edit of the pose head's last layer (no gradient descent).

The pose head is: token -> Linear -> ReLU -> Linear -> 519 pose numbers.
We keep the first layer and solve for a new last layer by ridge regression so that,
on reduced-size tokens, it outputs what the standard-size model outputs:

    minimize  || H W - P_teacher ||^2  +  lambda * || W - W_original ||^2

H holds the hidden activations for the reduced-size tokens. The second term keeps the
new weights close to the original ones; lambda is picked on validation frames.

Example:
  python ridge_head.py --size 256 --out_dir ~/projects/cs5100-out/ridge_256
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, required=True, help="Reduced input size, e.g. 256")
ap.add_argument("--teacher_size", type=int, default=512)
ap.add_argument("--root", default=os.path.expanduser("~/projects/cs5100-out"))
ap.add_argument("--out_dir", required=True)
ap.add_argument("--select", default="sum", choices=["sum", "mpjpe", "pa_mpjpe"],
                help="Validation number used to pick lambda (sum = MPJPE + PA-MPJPE)")
ap.add_argument("--repo", default=os.path.expanduser("~/projects/fast-sam-3d-body"))
args = ap.parse_args()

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

import numpy as np
import torch

from eval_12joints import GT_IDX, PRED_IDX, evaluate
from sam_3d_body import load_sam_3d_body_hf

DEV = "cuda"
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300]


def load_dir(path):
    out = {}
    for f in sorted((Path(path) / "samples").glob("*.npz")):
        with np.load(f, allow_pickle=False) as d:
            key = (str(d["sequence"]), int(d["frame_idx"]), int(d["person_idx"]))
            out[key] = {
                "token": d["pose_token"].astype(np.float32),
                "gt": d["gt_joints_3d"].astype(np.float64),
                "rot": d["cam_pose"][:3, :3].astype(np.float64),
                "file": f,
            }
    if not out:
        sys.exit(f"No samples under {path}")
    return out


def paired(split):
    s = load_dir(f"{args.root}/{split}_{args.size}")
    t = load_dir(f"{args.root}/{split}_{args.teacher_size}")
    keys = sorted(set(s) & set(t))
    return {
        "keys": keys,
        "s_tok": torch.from_numpy(np.stack([s[k]["token"] for k in keys])).to(DEV),
        "t_tok": torch.from_numpy(np.stack([t[k]["token"] for k in keys])).to(DEV),
        "gt": np.stack([s[k]["gt"] for k in keys]),
        "rots": [s[k]["rot"] for k in keys],
        "files": [s[k]["file"] for k in keys],
    }


def main():
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        model, _ = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
    model.float().eval()
    head = model.head_pose
    orig_proj = head.proj
    first, last = orig_proj.layers[0], orig_proj.layers[1]
    assert isinstance(last, torch.nn.Linear), "unexpected pose head layout"

    @torch.no_grad()
    def keypoints(proj, tok):
        head.proj = proj
        try:
            outs = []
            for i in range(0, len(tok), 256):
                init = model.init_pose.weight.expand(len(tok[i:i + 256]), -1)
                outs.append(head(tok[i:i + 256], init)["pred_keypoints_3d"])
            return torch.cat(outs)
        finally:
            head.proj = orig_proj

    def score(proj, data):
        kp = keypoints(proj, data["s_tok"]).double().cpu().numpy()
        res, _, _ = evaluate(kp[:, PRED_IDX], data["gt"][:, GT_IDX], data["rots"], False)
        return res["pa_mpjpe"], res["mpjpe"]

    train, val, test = paired("train"), paired("validation"), paired("test")
    print(f"frames: train {len(train['keys'])}, validation {len(val['keys'])}, test {len(test['keys'])}")

    with torch.no_grad():
        H = first(train["s_tok"]).double()                      # hidden activations, N x 1024
        H1 = torch.cat([H, torch.ones(len(H), 1, device=DEV, dtype=torch.float64)], dim=1)
        P_teacher = orig_proj(train["t_tok"]).double()          # what the 512 model outputs, N x 519
        W0 = torch.cat([last.weight.double().T, last.bias.double()[None]], dim=0)   # 1025 x 519
        gram = H1.T @ H1
        rhs = H1.T @ (P_teacher - H1 @ W0)
        scale = torch.trace(gram) / gram.shape[0]

    before = score(orig_proj, val)
    print(f"validation before: PA-MPJPE {before[0]:.2f} mm, MPJPE {before[1]:.2f} mm")
    rows, best = [], None
    for alpha in ALPHAS:
        lam = alpha * scale
        delta = torch.linalg.solve(gram + lam * torch.eye(gram.shape[0], device=DEV, dtype=torch.float64), rhs)
        W = (W0 + delta).float()
        proj = copy.deepcopy(orig_proj)
        with torch.no_grad():
            proj.layers[1].weight.copy_(W[:-1].T)
            proj.layers[1].bias.copy_(W[-1])
        pa, mp = score(proj, val)
        key = {"sum": pa + mp, "mpjpe": mp, "pa_mpjpe": pa}[args.select]
        rel = float(delta.norm() / W0.norm())
        rows.append({"alpha": alpha, "val_pa_mpjpe": pa, "val_mpjpe": mp, "relative_weight_change": rel})
        mark = ""
        if best is None or key < best["key"]:
            best = {"key": key, "alpha": alpha, "proj": proj, "pa": pa, "mp": mp}
            mark = " *"
        print(f"lambda x{alpha:<6g} | val PA-MPJPE {pa:6.2f} | val MPJPE {mp:6.2f} | weights moved {100 * rel:5.2f}%{mark}")

    keep_original = {"sum": sum(before), "mpjpe": before[1], "pa_mpjpe": before[0]}[args.select] <= best["key"]
    if keep_original:
        print("no lambda beats the original head on validation; keeping the original weights")
    chosen = orig_proj if keep_original else best["proj"]

    # Re-predict the test frames with the edited head.
    new_kp = keypoints(chosen, test["s_tok"]).cpu().numpy()
    dest = out_dir / "test" / "samples"
    dest.mkdir(parents=True, exist_ok=True)
    for f, kp in zip(test["files"], new_kp):
        with np.load(f, allow_pickle=False) as d:
            fields = {n: d[n] for n in d.files}
        fields["pred_keypoints_3d"] = kp
        np.savez(dest / f.name, **fields)
    torch.save(chosen.state_dict(), out_dir / "head_proj.pt")
    with open(out_dir / "ridge_log.json", "w") as f:
        json.dump({"size": args.size, "select": args.select, "val_before": before, "grid": rows,
                   "chosen_alpha": None if keep_original else best["alpha"],
                   "train_frames": len(train["keys"])}, f, indent=2)
    print(f"chosen: {'original head' if keep_original else 'lambda x%g' % best['alpha']}; "
          f"wrote {len(new_kp)} test predictions to {dest}")


if __name__ == "__main__":
    main()
