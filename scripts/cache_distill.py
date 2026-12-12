#!/usr/bin/env python
"""
Save everything needed to train the reduced-size encoder against the standard-size model,
so training never has to decode images or run the standard-size model again.

Per frame (same evenly spaced frames as cache_features.py):
  img.npy      the reduced-size image crop exactly as the model receives it
  target.npy   standard-size encoder features averaged down to the reduced grid (half precision)
  data.npz     crop geometry and camera (what the decoder needs), the standard-size model's
               keypoints and final pose token, the unchanged reduced-size model's keypoints,
               and 3DPW's joints for scoring validation frames

  python cache_distill.py --data_dir ~/data/3DPW --split train --max_samples 3000 \
      --size 256 --out_dir ~/projects/cs5100-out/distill_256/train
"""

import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--split", default="train")
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--teacher_size", type=int, default=512)
ap.add_argument("--max_samples", type=int, default=3000)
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

NULL = open(os.devnull, "w")
SKIP_KEYS = {"img", "mask"}


def bbox_from_poses2d(poses2d, padding=0.2):
    x, y, conf = poses2d
    valid = conf > 0.1
    if valid.sum() < 4:
        return None
    x1, x2, y1, y2 = x[valid].min(), x[valid].max(), y[valid].min(), y[valid].max()
    w, h = x2 - x1, y2 - y1
    return np.array([x1 - w * padding, y1 - h * padding, x2 + w * padding, y2 + h * padding])


def load_annotations(data_dir, split):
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


class Grab:
    """Keeps the encoder output, the batch given to the network and the final pose token of one run."""

    def __init__(self, model):
        self.feat = self.batch = None
        self.tokens = []
        model.backbone.register_forward_hook(self.feat_hook)
        model.head_pose.register_forward_hook(lambda m, inp, out: self.tokens.append(inp[0].detach()))
        inner = model.run_inference

        def run_inference(img, batch, *a, **k):
            self.batch = {key: v.detach().clone() for key, v in batch.items() if torch.is_tensor(v)}
            self.tokens.clear()
            return inner(img, batch, *a, **k)

        model.run_inference = run_inference

    def feat_hook(self, module, inputs, output):
        self.feat = (output[-1] if isinstance(output, tuple) else output).detach()


def build(size):
    os.environ["IMG_SIZE"] = str(size)
    with contextlib.redirect_stdout(NULL):
        model, cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    return est, Grab(model)


def main():
    data_dir = Path(os.path.expanduser(args.data_dir))
    out_dir = Path(os.path.expanduser(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    anns = load_annotations(data_dir, args.split)
    if 0 < args.max_samples < len(anns):
        keep = np.linspace(0, len(anns) - 1, args.max_samples).round().astype(int)
        anns = [anns[i] for i in keep]
    print(f"{len(anns)} frames from split '{args.split}'")

    student, s_grab = build(args.size)
    teacher, t_grab = build(args.teacher_size)

    def run(est, img, ann):
        with contextlib.redirect_stdout(NULL):
            return est.process_one_image(img, bboxes=ann["bbox"].reshape(1, 4),
                                         cam_int=torch.from_numpy(ann["cam_int"]).unsqueeze(0),
                                         inference_type="body")[0]

    img_mm = target_mm = None
    rows = {}
    keys = []
    img_is_uint8 = None
    for i, ann in enumerate(anns):
        img = cv2.imread(str(data_dir / "imageFiles" / ann["image_path"]))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t_out = run(teacher, img, ann)
        t_token = t_grab.tokens[-1][0].float().cpu().numpy()
        s_out = run(student, img, ann)
        crop = s_grab.batch["img"][0, 0].float()                    # (3, S, S)
        target = F.adaptive_avg_pool2d(t_grab.feat.float(), s_grab.feat.shape[-2:])[0]
        if img_mm is None:
            as255 = crop * 255
            img_is_uint8 = bool((as255 - as255.round()).abs().max() < 1e-3 and crop.max() <= 1.0)
            n = len(anns)
            img_mm = np.lib.format.open_memmap(out_dir / "img.npy", mode="w+",
                                               dtype=np.uint8 if img_is_uint8 else np.float16, shape=(n, *crop.shape))
            target_mm = np.lib.format.open_memmap(out_dir / "target.npy", mode="w+", dtype=np.float16,
                                                  shape=(n, *target.shape))
            mask = s_grab.batch.get("mask")
            mask_shape = list(mask.shape[1:]) if mask is not None else None
            print(f"crop {tuple(crop.shape)} stored as {'uint8' if img_is_uint8 else 'float16'}; "
                  f"batch keys: {sorted(s_grab.batch)}")
        k = len(keys)
        img_mm[k] = (crop * 255).round().byte().cpu().numpy() if img_is_uint8 else crop.cpu().numpy().astype(np.float16)
        target_mm[k] = target.cpu().numpy().astype(np.float16)
        if "mask" in s_grab.batch and float(s_grab.batch["mask"].abs().max()) != 0:
            sys.exit("mask is not empty; this cache assumes empty masks")
        row = {f"batch_{key}": v[0].float().cpu().numpy() for key, v in s_grab.batch.items() if key not in SKIP_KEYS}
        row.update({
            "teacher_kp": t_out["pred_keypoints_3d"], "teacher_token": t_token,
            "teacher_cam_t": t_out["pred_cam_t"], "student_kp": s_out["pred_keypoints_3d"],
            "gt_joints_3d": ann["gt_joints_3d"], "cam_pose": ann["cam_pose"],
        })
        for name, v in row.items():
            rows.setdefault(name, []).append(np.asarray(v))
        keys.append([ann["sequence"], ann["frame_idx"], ann["person_idx"]])
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(anns)} frames")
    img_mm.flush()
    target_mm.flush()
    np.savez(out_dir / "data.npz", **{name: np.stack(v) for name, v in rows.items()})
    with open(out_dir / "meta.json", "w") as f:
        json.dump({"n": len(keys), "size": args.size, "teacher_size": args.teacher_size, "split": args.split,
                   "img_uint8": img_is_uint8, "mask_shape": mask_shape, "keys": keys}, f)
    print(f"saved {len(keys)} frames to {out_dir}")


if __name__ == "__main__":
    main()
