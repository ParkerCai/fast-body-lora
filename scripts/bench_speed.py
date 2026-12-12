#!/usr/bin/env python
"""
Where does the time go? Times the whole network and its parts at one input size.

Pass 1 times the whole network with no extra hooks.
Pass 2 adds timers around the image encoder, the decoder and the pose head.
(The timers force the GPU to finish before reading the clock, so pass 2 is
slightly slower in total; use pass 1 for the headline number.)

  python bench_speed.py --data_dir ~/data/3DPW --img_size 256 --out ~/projects/cs5100-out/bench/plain_256.json
  python bench_speed.py --data_dir ~/data/3DPW --img_size 256 --compile --out ~/projects/cs5100-out/bench/compiled_256.json
"""

import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--img_size", type=int, default=512)
ap.add_argument("--n", type=int, default=300, help="Validation frames to time")
ap.add_argument("--warmup", type=int, default=30)
ap.add_argument("--compile", action="store_true", help="Turn on the repo's torch.compile speedups")
ap.add_argument("--repo", default=os.path.expanduser("~/projects/fast-sam-3d-body"))
args = ap.parse_args()

os.environ["IMG_SIZE"] = str(args.img_size)
FLAGS = {
    "USE_COMPILE": "1" if args.compile else "0",
    "USE_COMPILE_BACKBONE": "1" if args.compile else "0",
    "USE_TRT_BACKBONE": "0",
    "MHR_USE_CUDA_GRAPH": "0",
    "LAYER_DTYPE": "fp32",
    "SKIP_KEYPOINT_PROMPT": "1",
    "KEYPOINT_PROMPT_INTERM_INTERVAL": "999",
    "BODY_INTERM_PRED_LAYERS": "0,1,2",
    "MHR_NO_CORRECTIVES": "1",
    "DEBUG_NAN": "0",
}
os.environ.update(FLAGS)
sys.path.insert(0, args.repo)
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


def bbox_from_poses2d(p, padding=0.2):
    x, y, c = p
    v = c > 0.1
    if v.sum() < 4:
        return None
    x1, x2, y1, y2 = x[v].min(), x[v].max(), y[v].min(), y[v].max()
    w, h = x2 - x1, y2 - y1
    return np.array([x1 - w * padding, y1 - h * padding, x2 + w * padding, y2 + h * padding])


def load_frames(data_dir, n):
    out = []
    for pkl in sorted((Path(data_dir) / "sequenceFiles" / "validation").glob("*.pkl")):
        with open(pkl, "rb") as f:
            seq = pickle.load(f, encoding="latin1")
        for frame in range(0, len(seq["poses"][0]), 5):
            if not seq["campose_valid"][0][frame]:
                continue
            bbox = bbox_from_poses2d(seq["poses2d"][0][frame])
            if bbox is not None:
                out.append((f"{pkl.stem}/image_{frame:05d}.jpg", bbox,
                            np.asarray(seq["cam_intrinsics"], dtype=np.float32)))
    keep = np.linspace(0, len(out) - 1, min(n, len(out))).round().astype(int)
    return [out[i] for i in keep]


def quiet():
    return contextlib.redirect_stdout(open(os.devnull, "w"))


def main():
    data_dir = Path(os.path.expanduser(args.data_dir))
    frames = load_frames(data_dir, args.n + args.warmup)
    images = [cv2.cvtColor(cv2.imread(str(data_dir / "imageFiles" / p)), cv2.COLOR_BGR2RGB) for p, _, _ in frames]

    with quiet():
        model, cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)

    model_ms = []
    inner = model.run_inference

    def timed(*a, **k):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = inner(*a, **k)
        torch.cuda.synchronize()
        model_ms.append((time.perf_counter() - t0) * 1000)
        return r

    model.run_inference = timed

    def run(i):
        _, bbox, cam = frames[i]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with quiet():
            est.process_one_image(images[i], bboxes=bbox.reshape(1, 4),
                                  cam_int=torch.from_numpy(cam).unsqueeze(0), inference_type="body")
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000

    t0 = time.time()
    for i in range(args.warmup):
        run(i)
    warmup_s = time.time() - t0

    # Pass 1: whole network, no part timers.
    model_ms.clear()
    torch.cuda.reset_peak_memory_stats()
    pipeline = [run(i) for i in range(args.warmup, len(frames))]
    total = list(model_ms)
    peak_mb = torch.cuda.max_memory_allocated() / 2**20

    # Pass 2: add timers around the parts.
    parts = {"encoder": model.backbone, "decoder": model.decoder, "pose_head": model.head_pose}
    acc = {k: 0.0 for k in parts}
    start = {}

    def pre(name):
        def f(m, i):
            torch.cuda.synchronize()
            start[name] = time.perf_counter()
        return f

    def post(name):
        def f(m, i, o):
            torch.cuda.synchronize()
            acc[name] += (time.perf_counter() - start[name]) * 1000
        return f

    for name, mod in parts.items():
        mod.register_forward_pre_hook(pre(name))
        mod.register_forward_hook(post(name))
    n2 = 0
    for i in range(args.warmup, len(frames)):
        run(i)
        n2 += 1

    stats = {
        "img_size": args.img_size,
        "compiled": args.compile,
        "n_frames": len(total),
        "warmup_seconds": warmup_s,
        "model_ms_mean": float(np.mean(total)),
        "model_ms_median": float(np.median(total)),
        "model_ms_std": float(np.std(total)),
        "pipeline_ms_mean": float(np.mean(pipeline)),
        "pipeline_ms_median": float(np.median(pipeline)),
        "peak_memory_allocated_mb": peak_mb,
        # The pose head runs inside the decoder, so its time is also counted in "decoder".
        "part_ms_mean": {k: v / n2 for k, v in acc.items()},
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "flags": FLAGS,
    }
    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(stats, f, indent=2)
    p = stats["part_ms_mean"]
    print(f"{'compiled' if args.compile else 'plain'} {args.img_size}: network {stats['model_ms_mean']:.1f} ms "
          f"(median {stats['model_ms_median']:.1f}) | pipeline {stats['pipeline_ms_mean']:.1f} ms | "
          f"encoder {p['encoder']:.1f} | decoder {p['decoder']:.1f} | pose head {p['pose_head']:.1f} | "
          f"peak {peak_mb:.0f} MB | warm-up {warmup_s:.0f} s")


if __name__ == "__main__":
    main()
