#!/usr/bin/env python
"""
Speed benchmark for one model setup (input size, optional merged LoRA), plain PyTorch.

Measured on the same fixed test frames, images already in memory:
  encoder      image encoder alone, frames per second, at each batch size
  full model   encoder + decoder + pose head, frames per second, at each batch size
  parts        where the full-model time goes (encoder / decoder layers / pose head / rest)
  pipeline     per-frame time of the normal one-image call (crop on CPU + network + copy out)
  memory       peak GPU memory at each batch size

Batches hold several images with one person each. The script checks that a batched run
gives the same keypoints as running the frames one at a time.

  python bench_full.py --data_dir ~/data/3DPW --size 256 --out bench/256_round1.json
"""

import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--lora", default=None, help="LoRA file; merged into the encoder weights before timing")
ap.add_argument("--batches", default="1,8,16,32")
ap.add_argument("--n_frames", type=int, default=64)
ap.add_argument("--frames_per_test", type=int, default=192, help="Frames timed per batch size (at least 8 runs)")
ap.add_argument("--label", default=None)
ap.add_argument("--repo", default=os.path.expanduser("~/projects/fast-sam-3d-body"))
args = ap.parse_args()

os.environ["IMG_SIZE"] = str(args.size)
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


def quiet():
    return contextlib.redirect_stdout(NULL)


def sync():
    torch.cuda.synchronize()


def load_frames(data_dir, n):
    anns = []
    for pkl in sorted((Path(data_dir) / "sequenceFiles" / "test").glob("*.pkl")):
        with open(pkl, "rb") as f:
            seq = pickle.load(f, encoding="latin1")
        for frame in range(0, len(seq["poses"][0]), 25):
            if not seq["campose_valid"][0][frame]:
                continue
            x, y, conf = seq["poses2d"][0][frame]
            ok = conf > 0.1
            if ok.sum() < 4:
                continue
            w, h = x[ok].max() - x[ok].min(), y[ok].max() - y[ok].min()
            bbox = np.array([x[ok].min() - 0.2 * w, y[ok].min() - 0.2 * h, x[ok].max() + 0.2 * w, y[ok].max() + 0.2 * h])
            anns.append((f"{pkl.stem}/image_{frame:05d}.jpg", bbox, np.asarray(seq["cam_intrinsics"], dtype=np.float32)))
    keep = np.linspace(0, len(anns) - 1, n).round().astype(int)
    frames = []
    for i in keep:
        path, bbox, cam = anns[i]
        img = cv2.cvtColor(cv2.imread(str(Path(data_dir) / "imageFiles" / path)), cv2.COLOR_BGR2RGB)
        frames.append((img, bbox, cam))
    return frames


def main():
    data_dir = Path(os.path.expanduser(args.data_dir))
    frames = load_frames(data_dir, args.n_frames)
    batches = [int(b) for b in args.batches.split(",")]

    with quiet():
        model, cfg = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3")
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    if args.lora:
        from lora import load_lora, merge

        wrapped, _ = load_lora(model.backbone.encoder, os.path.expanduser(args.lora))
        merge(model.backbone.encoder, wrapped)

    def cpu_batch(idx):
        """Crops for these frames, stacked as (images, 1 person, ...). Runs on the CPU."""
        parts = [prepare_batch(frames[i][0], est.transform, frames[i][1].reshape(1, 4)) for i in idx]
        batch = {k: torch.cat([p[k] for p in parts], 0) for k in parts[0] if torch.is_tensor(parts[0][k])}
        batch["cam_int"] = torch.from_numpy(np.stack([frames[i][2] for i in idx])).float()
        return batch

    def gpu_batch(idx):
        return recursive_to(cpu_batch(idx), "cuda")

    @torch.no_grad()
    def forward(batch):
        with quiet():
            model._initialize_batch(batch)
            return model.forward_step(batch, decoder_type="body")

    def chunks(b):
        """Frame index lists of size b, cycling over the fixed frames."""
        n_runs = max(8, args.frames_per_test // b)
        return [[(r * b + j) % len(frames) for j in range(b)] for r in range(n_runs)]

    result = {"label": args.label or str(args.size), "size": args.size, "lora": args.lora, "flags": FLAGS,
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "n_frames": len(frames),
              "batch": {}}

    # ---- check: batched run equals one-at-a-time run ----
    idx = list(range(8))
    one = torch.cat([forward(gpu_batch([i]))["mhr"]["pred_keypoints_3d"] for i in idx])
    many = forward(gpu_batch(idx))["mhr"]["pred_keypoints_3d"]
    result["batched_vs_single_max_mm"] = float((one - many).abs().max() * 1000)
    print(f"[{result['label']}] batched vs one-at-a-time keypoints: max difference "
          f"{result['batched_vs_single_max_mm']:.3f} mm")

    # ---- pipeline latency, one image per call (the normal way the repo is used) ----
    def one_call(i):
        img, bbox, cam = frames[i]
        with quiet():
            est.process_one_image(img, bboxes=bbox.reshape(1, 4), cam_int=torch.from_numpy(cam).unsqueeze(0),
                                  inference_type="body")

    for i in range(10):
        one_call(i)
    ms = []
    for i in range(len(frames)):
        sync()
        t0 = time.perf_counter()
        one_call(i)
        sync()
        ms.append((time.perf_counter() - t0) * 1000)
    result["pipeline_ms_median"] = float(np.median(ms))
    result["pipeline_ms_mean"] = float(np.mean(ms))

    # CPU cost of making the crop for one image
    t0 = time.perf_counter()
    for i in range(len(frames)):
        cpu_batch([i])
    result["crop_cpu_ms_per_image"] = (time.perf_counter() - t0) * 1000 / len(frames)

    # ---- per batch size ----
    part_ms = {}

    def add(name, dt):
        part_ms[name] = part_ms.get(name, 0.0) + dt * 1000

    timing_parts = [False]
    stamp = {}

    def pre(name):
        def hook(*a):
            if timing_parts[0]:
                sync()
                stamp[name] = time.perf_counter()
        return hook

    def post(name):
        def hook(*a):
            if timing_parts[0]:
                sync()
                add(name, time.perf_counter() - stamp[name])
        return hook

    model.backbone.register_forward_pre_hook(pre("encoder"))
    model.backbone.register_forward_hook(post("encoder"))
    model.head_pose.register_forward_pre_hook(pre("pose_head"))
    model.head_pose.register_forward_hook(post("pose_head"))
    inner_decoder = model.forward_decoder

    def timed_decoder(*a, **k):
        if not timing_parts[0]:
            return inner_decoder(*a, **k)
        sync()
        t0 = time.perf_counter()
        out = inner_decoder(*a, **k)
        sync()
        add("decoder_total", time.perf_counter() - t0)
        return out

    model.forward_decoder = timed_decoder

    for b in batches:
        runs = chunks(b)
        entry = {}
        try:
            gpu_batches = [gpu_batch(idx) for idx in runs[:4]]
            # encoder alone, on the exact inputs the encoder gets
            xs = []
            for gb in gpu_batches:
                model._initialize_batch(gb)
                xs.append(model.data_preprocess(model._flatten_person(gb["img"])).type(model.backbone_dtype))
            with torch.no_grad():
                for _ in range(3):
                    model.backbone(xs[0])
                sync()
                torch.cuda.reset_peak_memory_stats()
                t = []
                for r in range(len(runs)):
                    sync()
                    t0 = time.perf_counter()
                    model.backbone(xs[r % len(xs)])
                    sync()
                    t.append(time.perf_counter() - t0)
            entry["encoder_ms_per_batch"] = float(np.median(t) * 1000)
            entry["encoder_fps"] = b / float(np.median(t))
            entry["encoder_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20

            # full model, inputs already on the GPU
            for _ in range(3):
                forward(gpu_batches[0])
            sync()
            torch.cuda.reset_peak_memory_stats()
            t = []
            for r in range(len(runs)):
                gb = gpu_batches[r % len(gpu_batches)]
                sync()
                t0 = time.perf_counter()
                forward(gb)
                sync()
                t.append(time.perf_counter() - t0)
            entry["full_ms_per_batch"] = float(np.median(t) * 1000)
            entry["full_ms_per_frame"] = entry["full_ms_per_batch"] / b
            entry["full_fps"] = b / float(np.median(t))
            entry["full_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20

            # where the time goes (separate pass: the extra waits slow it a little)
            part_ms.clear()
            timing_parts[0] = True
            t_all = 0.0
            for r in range(len(runs)):
                gb = gpu_batches[r % len(gpu_batches)]
                sync()
                t0 = time.perf_counter()
                forward(gb)
                sync()
                t_all += (time.perf_counter() - t0) * 1000
            timing_parts[0] = False
            n = len(runs)
            enc, dec, head = part_ms["encoder"] / n, part_ms["decoder_total"] / n, part_ms["pose_head"] / n
            entry["parts_ms_per_batch"] = {
                "encoder": enc, "decoder_layers": dec - head, "pose_head_4_calls": head,
                "rest": t_all / n - enc - dec, "total": t_all / n,
            }

            # end to end with crops made on the CPU inside the timed region
            t = []
            for r in range(min(len(runs), 8)):
                sync()
                t0 = time.perf_counter()
                out = forward(gpu_batch(runs[r]))
                out["mhr"]["pred_keypoints_3d"].cpu()
                sync()
                t.append(time.perf_counter() - t0)
            entry["end_to_end_ms_per_frame"] = float(np.median(t) * 1000 / b)
            entry["end_to_end_fps"] = b / float(np.median(t))
        except torch.OutOfMemoryError:
            entry["error"] = "out of memory"
            torch.cuda.empty_cache()
        result["batch"][str(b)] = entry
        if "error" in entry:
            print(f"[{result['label']}] batch {b}: out of memory")
            continue
        p = entry["parts_ms_per_batch"]
        print(f"[{result['label']}] batch {b:2d} | encoder {entry['encoder_fps']:6.1f} fps | full model "
              f"{entry['full_fps']:6.1f} fps ({entry['full_ms_per_frame']:.1f} ms/frame) | end to end "
              f"{entry['end_to_end_fps']:6.1f} fps | peak {entry['full_peak_mb']:.0f} MB | parts ms: encoder "
              f"{p['encoder']:.1f}, decoder layers {p['decoder_layers']:.1f}, pose head {p['pose_head_4_calls']:.1f}, "
              f"rest {p['rest']:.1f}")

    print(f"[{result['label']}] one-image pipeline {result['pipeline_ms_median']:.1f} ms | "
          f"CPU crop {result['crop_cpu_ms_per_image']:.1f} ms per image")
    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
