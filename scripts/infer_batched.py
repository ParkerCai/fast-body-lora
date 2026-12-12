#!/usr/bin/env python
"""
Same frames and outputs as infer_3dpw.py, but the network runs on several images at once
(one person per image). Used to check that batched inference keeps the accuracy, and to
time a whole pass including reading the image files.

  python infer_batched.py --data_dir ~/data/3DPW --split test --img_size 256 --batch 32 \
      --max_samples 2000 --out_dir ~/projects/cs5100-out/test_256_batch32
"""

import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--split", default="test")
ap.add_argument("--img_size", type=int, default=256)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--max_samples", type=int, default=2000)
ap.add_argument("--lora", default=None, help="LoRA file; merged into the encoder weights")
ap.add_argument("--repo", default=os.path.expanduser("~/projects/fast-sam-3d-body"))
args = ap.parse_args()

os.environ["IMG_SIZE"] = str(args.img_size)
FLAGS = {
    "USE_COMPILE": "0", "USE_COMPILE_BACKBONE": "0", "USE_TRT_BACKBONE": "0",
    "MHR_USE_CUDA_GRAPH": "0", "LAYER_DTYPE": "fp32", "SKIP_KEYPOINT_PROMPT": "1",
    "KEYPOINT_PROMPT_INTERM_INTERVAL": "999", "BODY_INTERM_PRED_LAYERS": "0,1,2",
    "MHR_NO_CORRECTIVES": "1", "DEBUG_NAN": "0",
}
os.environ.update(FLAGS)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, args.repo)
sys.path.append(HERE)
os.chdir(args.repo)

import contextlib
import json
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body_hf
from sam_3d_body.data.utils.prepare_batch import prepare_batch
from sam_3d_body.utils import recursive_to

NULL = open(os.devnull, "w")


def load_annotations(data_dir, split):
    out = []
    for pkl in sorted((Path(data_dir) / "sequenceFiles" / split).glob("*.pkl")):
        with open(pkl, "rb") as f:
            seq = pickle.load(f, encoding="latin1")
        for frame in range(len(seq["poses"][0])):
            for person in range(len(seq["poses"])):
                if not seq["campose_valid"][person][frame]:
                    continue
                x, y, conf = seq["poses2d"][person][frame]
                ok = conf > 0.1
                if ok.sum() < 4:
                    continue
                w, h = x[ok].max() - x[ok].min(), y[ok].max() - y[ok].min()
                out.append({
                    "image_path": f"{pkl.stem}/image_{frame:05d}.jpg",
                    "bbox": np.array([x[ok].min() - 0.2 * w, y[ok].min() - 0.2 * h,
                                      x[ok].max() + 0.2 * w, y[ok].max() + 0.2 * h]),
                    "cam_int": np.asarray(seq["cam_intrinsics"], dtype=np.float32),
                    "cam_pose": np.asarray(seq["cam_poses"][frame], dtype=np.float64),
                    "gt_joints_3d": np.asarray(seq["jointPositions"][person][frame]).reshape(24, 3),
                    "sequence": pkl.stem, "frame_idx": frame, "person_idx": person,
                })
    return out


def main():
    data_dir = Path(os.path.expanduser(args.data_dir))
    out_dir = Path(os.path.expanduser(args.out_dir))
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    anns = load_annotations(data_dir, args.split)
    if 0 < args.max_samples < len(anns):
        keep = np.linspace(0, len(anns) - 1, args.max_samples).round().astype(int)
        anns = [anns[i] for i in keep]

    with contextlib.redirect_stdout(NULL):
        model, cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    if args.lora:
        from lora import load_lora, merge

        wrapped, _ = load_lora(model.backbone.encoder, os.path.expanduser(args.lora))
        merge(model.backbone.encoder, wrapped)

    @torch.no_grad()
    def run(group, imgs):
        parts = [prepare_batch(img, est.transform, a["bbox"].reshape(1, 4)) for a, img in zip(group, imgs)]
        batch = {k: torch.cat([p[k] for p in parts], 0) for k in parts[0] if torch.is_tensor(parts[0][k])}
        batch["cam_int"] = torch.from_numpy(np.stack([a["cam_int"] for a in group])).float()
        batch = recursive_to(batch, "cuda")
        with contextlib.redirect_stdout(NULL):
            model._initialize_batch(batch)
            out = model.forward_step(batch, decoder_type="body")
        return out["mhr"]["pred_keypoints_3d"].float().cpu().numpy()

    read_s = net_s = 0.0
    saved = 0
    torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()
    for start in range(0, len(anns), args.batch):
        group = anns[start:start + args.batch]
        t0 = time.perf_counter()
        imgs = [cv2.cvtColor(cv2.imread(str(data_dir / "imageFiles" / a["image_path"])), cv2.COLOR_BGR2RGB)
                for a in group]
        read_s += time.perf_counter() - t0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        kps = run(group, imgs)
        torch.cuda.synchronize()
        if start > 0:                      # the first batch includes warm-up
            net_s += time.perf_counter() - t0
        for a, kp in zip(group, kps):
            np.savez(out_dir / "samples" / f"sample_{saved:05d}.npz", pred_keypoints_3d=kp,
                     gt_joints_3d=a["gt_joints_3d"], cam_pose=a["cam_pose"], cam_int=a["cam_int"], bbox=a["bbox"],
                     image_path=a["image_path"], sequence=a["sequence"], frame_idx=a["frame_idx"],
                     person_idx=a["person_idx"])
            saved += 1
    total_s = time.perf_counter() - t_all
    timed_frames = len(anns) - min(args.batch, len(anns))
    stats = {"img_size": args.img_size, "batch": args.batch, "n_frames": saved, "lora": args.lora,
             "crop_and_network_fps": timed_frames / net_s, "crop_and_network_ms_per_frame": net_s / timed_frames * 1000,
             "image_read_ms_per_frame": read_s / len(anns) * 1000, "whole_pass_seconds": total_s,
             "peak_memory_allocated_mb": torch.cuda.max_memory_allocated() / 2**20, "flags": FLAGS}
    with open(out_dir / "timing_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[{args.img_size} batch {args.batch}{' lora' if args.lora else ''}] crop + network "
          f"{stats['crop_and_network_fps']:.1f} fps | reading image files {stats['image_read_ms_per_frame']:.1f} ms "
          f"per frame | whole pass {total_s:.0f} s | peak {stats['peak_memory_allocated_mb']:.0f} MB")


if __name__ == "__main__":
    main()
