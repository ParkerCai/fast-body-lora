#!/usr/bin/env python
"""
Diagnostic: is the accuracy lost in the image encoder or in the decoder?

Two copies of the model are loaded: a teacher at the standard size and a student at the
reduced size. For every validation frame we run four variants and save each in the
format eval_12joints.py reads:

  teacher            standard size, untouched                      (setup A)
  student            reduced size, untouched                       (setup B)
  pooled_teacher     reduced-size decoder, but fed the teacher's encoder features
                     averaged 2x2 down to the student's grid
  upsampled_student  standard-size decoder, but fed the student's encoder features
                     stretched up to the teacher's grid

If pooled_teacher is about as good as teacher, the loss is in the encoder's features and
the small grid is fine. If it is about as bad as student, the decoder needs the fine grid.

  python diag_features.py --data_dir ~/data/3DPW --size 256 --out_dir ~/projects/cs5100-out/diag_256
"""

import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--teacher_size", type=int, default=512)
ap.add_argument("--split", default="validation")
ap.add_argument("--max_samples", type=int, default=1000)
ap.add_argument("--repo", default=os.path.expanduser("~/projects/fast-sam-3d-body"))
args = ap.parse_args()

os.environ.update({
    "USE_COMPILE": "0", "USE_COMPILE_BACKBONE": "0", "USE_TRT_BACKBONE": "0",
    "MHR_USE_CUDA_GRAPH": "0", "LAYER_DTYPE": "fp32", "SKIP_KEYPOINT_PROMPT": "1",
    "KEYPOINT_PROMPT_INTERM_INTERVAL": "999", "BODY_INTERM_PRED_LAYERS": "0,1,2",
    "MHR_NO_CORRECTIVES": "1", "DEBUG_NAN": "0",
})
sys.path.insert(0, args.repo)
os.chdir(args.repo)

import contextlib
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body_hf


def bbox_from_poses2d(poses2d, padding=0.2):
    x, y, conf = poses2d
    valid = conf > 0.1
    if valid.sum() < 4:
        return None
    x1, x2, y1, y2 = x[valid].min(), x[valid].max(), y[valid].min(), y[valid].max()
    w, h = x2 - x1, y2 - y1
    return np.array([x1 - w * padding, y1 - h * padding, x2 + w * padding, y2 + h * padding])


def load_annotations(data_dir, split):
    """Same frames, in the same order, as infer_3dpw.py."""
    out = []
    for pkl in sorted((Path(data_dir) / "sequenceFiles" / split).glob("*.pkl")):
        with open(pkl, "rb") as f:
            seq = pickle.load(f, encoding="latin1")
        for frame in range(len(seq["poses"][0])):
            for person in range(len(seq["poses"])):
                if not seq["campose_valid"][person][frame]:
                    continue
                bbox = bbox_from_poses2d(seq["poses2d"][person][frame])
                if bbox is None:
                    continue
                out.append({
                    "image_path": f"{pkl.stem}/image_{frame:05d}.jpg", "bbox": bbox,
                    "cam_int": np.asarray(seq["cam_intrinsics"], dtype=np.float32),
                    "cam_pose": np.asarray(seq["cam_poses"][frame], dtype=np.float64),
                    "gt_joints_3d": np.asarray(seq["jointPositions"][person][frame]).reshape(24, 3),
                    "sequence": pkl.stem, "frame_idx": frame, "person_idx": person,
                })
    return out


def quiet():
    return contextlib.redirect_stdout(open(os.devnull, "w"))


class Encoder:
    """Records what the image encoder outputs and can swap in something else."""

    def __init__(self, model):
        self.last = None
        self.replacement = None
        model.backbone.register_forward_hook(self.hook)

    def hook(self, module, inputs, output):
        feats = output[-1] if isinstance(output, tuple) else output
        self.last = feats.detach()
        if self.replacement is None:
            return None
        new = self.replacement.to(feats.dtype)
        return (*output[:-1], new) if isinstance(output, tuple) else new


def build(size):
    os.environ["IMG_SIZE"] = str(size)
    with quiet():
        model, cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    return est, Encoder(model)


def main():
    data_dir = Path(os.path.expanduser(args.data_dir))
    out_dir = Path(os.path.expanduser(args.out_dir))
    anns = load_annotations(data_dir, args.split)
    if 0 < args.max_samples < len(anns):
        keep = np.linspace(0, len(anns) - 1, args.max_samples).round().astype(int)
        anns = [anns[i] for i in keep]
    print(f"{len(anns)} frames from split '{args.split}'")

    teacher, t_enc = build(args.teacher_size)
    student, s_enc = build(args.size)

    def run(est, img, ann):
        with quiet():
            preds = est.process_one_image(
                img, bboxes=ann["bbox"].reshape(1, 4),
                cam_int=torch.from_numpy(ann["cam_int"]).unsqueeze(0), inference_type="body")
        return preds[0]["pred_keypoints_3d"] if preds else None

    modes = ["teacher", "student", "pooled_teacher", "upsampled_student"]
    for m in modes:
        (out_dir / m / "samples").mkdir(parents=True, exist_ok=True)
    cos, rel, saved = [], [], 0

    for i, ann in enumerate(anns):
        img = cv2.imread(str(data_dir / "imageFiles" / ann["image_path"]))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        out = {}

        t_enc.replacement = s_enc.replacement = None
        out["teacher"] = run(teacher, img, ann)
        t_feat = t_enc.last                      # (1, C, 32, 32) at 512
        out["student"] = run(student, img, ann)
        s_feat = s_enc.last                      # (1, C, 16, 16) at 256

        pooled = F.adaptive_avg_pool2d(t_feat.float(), s_feat.shape[-2:])
        s_enc.replacement = pooled
        out["pooled_teacher"] = run(student, img, ann)
        s_enc.replacement = None

        t_enc.replacement = F.interpolate(s_feat.float(), size=t_feat.shape[-2:], mode="bilinear", align_corners=False)
        out["upsampled_student"] = run(teacher, img, ann)
        t_enc.replacement = None

        if any(v is None for v in out.values()):
            continue
        a, b = s_feat.float().flatten(2), pooled.flatten(2)          # (1, C, tokens)
        cos.append(float(F.cosine_similarity(a, b, dim=1).mean()))
        rel.append(float((a - b).norm() / b.norm()))

        for m in modes:
            np.savez(
                out_dir / m / "samples" / f"sample_{saved:05d}.npz",
                pred_keypoints_3d=out[m], gt_joints_3d=ann["gt_joints_3d"], cam_pose=ann["cam_pose"],
                sequence=ann["sequence"], frame_idx=ann["frame_idx"], person_idx=ann["person_idx"],
            )
        saved += 1
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{len(anns)} frames")

    stats = {
        "size": args.size, "teacher_size": args.teacher_size, "n_frames": saved,
        "teacher_grid": list(t_feat.shape[-2:]), "student_grid": list(s_feat.shape[-2:]),
        "feature_channels": int(t_feat.shape[1]),
        "cosine_student_vs_pooled_teacher": float(np.mean(cos)),
        "relative_error_student_vs_pooled_teacher": float(np.mean(rel)),
    }
    with open(out_dir / "feature_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
