#!/usr/bin/env python
"""
Save image-encoder features for the same frames at two input sizes.

For every frame this stores, in half precision:
  student   the reduced-size encoder output                (C, h, w), e.g. 1280 x 16 x 16
  target    the standard-size encoder output averaged down to the same grid

A feature-level edit is then fitted to turn "student" into "target".

  python cache_features.py --data_dir ~/data/3DPW --split train --max_samples 3000 \
      --size 256 --out_dir ~/projects/cs5100-out/feats_256/train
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
ap.add_argument("--inputs_only", action="store_true",
                help="Only save the reduced-size encoder inputs (input.npy), for training the encoder")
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
                    "sequence": pkl.stem, "frame_idx": frame, "person_idx": person,
                })
    return out


def quiet():
    return contextlib.redirect_stdout(open(os.devnull, "w"))


class Grab:
    def __init__(self, model):
        self.last = None
        self.inp = None
        model.backbone.register_forward_hook(self.hook)
        model.backbone.register_forward_pre_hook(self.pre_hook)

    def pre_hook(self, module, inputs):
        self.inp = inputs[0].detach()

    def hook(self, module, inputs, output):
        self.last = (output[-1] if isinstance(output, tuple) else output).detach()


def build(size):
    os.environ["IMG_SIZE"] = str(size)
    with quiet():
        model, cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    return est, Grab(model)


def save_inputs(data_dir, out_dir, anns, student, grab):
    """Saves the normalized image crop the encoder receives, one per frame, in half precision."""
    mm, keys = None, []
    for i, ann in enumerate(anns):
        img = cv2.imread(str(data_dir / "imageFiles" / ann["image_path"]))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        with quiet():
            student.process_one_image(img, bboxes=ann["bbox"].reshape(1, 4),
                                      cam_int=torch.from_numpy(ann["cam_int"]).unsqueeze(0), inference_type="body")
        x = grab.inp[0].float()
        if mm is None:
            mm = np.lib.format.open_memmap(out_dir / "input.npy", mode="w+", dtype=np.float16,
                                           shape=(len(anns), *x.shape))
        mm[len(keys)] = x.cpu().numpy().astype(np.float16)
        keys.append([ann["sequence"], ann["frame_idx"], ann["person_idx"]])
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(anns)} frames")
    mm.flush()
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        same = json.load(open(meta_path))["keys"] == keys
        print("frames match the saved features:", same)
        if not same:
            sys.exit("input frames do not line up with the saved features")
    with open(out_dir / "meta_inputs.json", "w") as f:
        json.dump({"n": len(keys), "shape": list(mm.shape), "keys": keys}, f)
    print(f"saved {len(keys)} encoder inputs, shape {tuple(mm.shape[1:])}, to {out_dir}")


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
    if args.inputs_only:
        save_inputs(data_dir, out_dir, anns, student, s_grab)
        return
    teacher, t_grab = build(args.teacher_size)

    def run(est, img, ann):
        with quiet():
            est.process_one_image(img, bboxes=ann["bbox"].reshape(1, 4),
                                  cam_int=torch.from_numpy(ann["cam_int"]).unsqueeze(0), inference_type="body")

    student_mm = target_mm = input_mm = None
    keys = []
    for i, ann in enumerate(anns):
        img = cv2.imread(str(data_dir / "imageFiles" / ann["image_path"]))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        run(teacher, img, ann)
        run(student, img, ann)
        s = s_grab.last[0].float()
        t = F.adaptive_avg_pool2d(t_grab.last.float(), s.shape[-2:])[0]
        if student_mm is None:
            shape = (len(anns), *s.shape)
            student_mm = np.lib.format.open_memmap(out_dir / "student.npy", mode="w+", dtype=np.float16, shape=shape)
            target_mm = np.lib.format.open_memmap(out_dir / "target.npy", mode="w+", dtype=np.float16, shape=shape)
            input_mm = np.lib.format.open_memmap(out_dir / "input.npy", mode="w+", dtype=np.float16,
                                                 shape=(len(anns), *s_grab.inp.shape[1:]))
        input_mm[len(keys)] = s_grab.inp[0].float().cpu().numpy().astype(np.float16)
        student_mm[len(keys)] = s.cpu().numpy().astype(np.float16)
        target_mm[len(keys)] = t.cpu().numpy().astype(np.float16)
        keys.append([ann["sequence"], ann["frame_idx"], ann["person_idx"]])
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(anns)} frames")
    student_mm.flush()
    target_mm.flush()
    input_mm.flush()
    with open(out_dir / "meta_inputs.json", "w") as f:
        json.dump({"n": len(keys), "shape": list(input_mm.shape), "keys": keys}, f)
    with open(out_dir / "meta.json", "w") as f:
        json.dump({"n": len(keys), "shape": list(student_mm.shape), "size": args.size,
                   "teacher_size": args.teacher_size, "keys": keys}, f)
    print(f"saved {len(keys)} frames, feature shape {tuple(student_mm.shape[1:])}, to {out_dir}")


if __name__ == "__main__":
    main()
