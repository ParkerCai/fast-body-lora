#!/usr/bin/env python
"""
Run Fast SAM 3D Body on sampled 3DPW frames at one input size and save, per frame:

  pred_keypoints_3d  the model's 70 keypoints (camera frame, meters)
  pose_token         the final decoder token that the pose head reads (1024 numbers)
  gt_joints_3d       3DPW's 24 SMPL joints (world frame), plus cam_pose to rotate them

It also records latency (after a warm-up) and peak GPU memory.
With --stabilize, the raw samples stay intact and a separate samples_stabilized/
directory contains filtered joints and rig parameters for sequential video.

Setup used for every run, so comparisons are fair:
  - ground-truth person boxes and camera intrinsics (no detector, no field-of-view model)
  - body decoder only (the hand decoder is not needed for the 12 limb joints)
  - plain PyTorch: no torch.compile, no TensorRT

Example:
  python infer_3dpw.py --data_dir ~/data/3DPW --split test --img_size 384 \
      --max_samples 1000 --out_dir ~/projects/cs5100-out/test_384
"""

import argparse
import os
import sys


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="3DPW root (holds imageFiles/ and sequenceFiles/)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--max_samples", type=int, default=-1, help="Evenly spaced subset of this size")
    ap.add_argument("--warmup", type=int, default=20, help="Frames run before timing starts")
    ap.add_argument("--repo", default=os.path.expanduser("~/projects/fast-sam-3d-body"))
    ap.add_argument("--model", default="facebook/sam-3d-body-dinov3")
    ap.add_argument("--feature_edit", default=None,
                    help="File from fit_feature_edit.py; applied to the encoder output before the decoder")
    ap.add_argument("--lora", default=None, help="File from train_lora.py; LoRA layers added to the encoder")
    ap.add_argument("--lora_merge", action="store_true",
                    help="Add the LoRA updates into the encoder weights, so no extra layers run")
    ap.add_argument("--stabilize", action="store_true",
                    help="Also save temporally filtered poses for consecutive frames of each person")
    ap.add_argument("--sequence", help="Process one 3DPW sequence, e.g. downtown_arguing_00")
    ap.add_argument("--frame_range", type=int, nargs=2, metavar=("START", "STOP"),
                    help="Use source frames START through STOP-1 in each selected sequence")
    opts = ap.parse_args()
    if opts.frame_range and not 0 <= opts.frame_range[0] < opts.frame_range[1]:
        ap.error("--frame_range requires 0 <= START < STOP")
    return opts


args = parse_args()

# These must be set before the repo's modules are imported.
os.environ["IMG_SIZE"] = str(args.img_size)
FLAGS = {
    "USE_COMPILE": "0",
    "USE_COMPILE_BACKBONE": "0",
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
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, args.repo)
sys.path.append(SCRIPTS_DIR)
os.chdir(args.repo)

import contextlib
import json
from itertools import groupby
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body_hf


def bbox_from_poses2d(poses2d, padding=0.2):
    """Box around the visible 2D keypoints (3 x 18: x, y, confidence), as in the repo's 3DPW script."""
    x, y, conf = poses2d
    valid = conf > 0.1
    if valid.sum() < 4:
        return None
    x1, x2 = x[valid].min(), x[valid].max()
    y1, y2 = y[valid].min(), y[valid].max()
    w, h = x2 - x1, y2 - y1
    return np.array([x1 - w * padding, y1 - h * padding, x2 + w * padding, y2 + h * padding])


def load_annotations(data_dir, split, sequence=None, frame_range=None):
    out = []
    for pkl in sorted((Path(data_dir) / "sequenceFiles" / split).glob("*.pkl")):
        if sequence and pkl.stem != sequence:
            continue
        with open(pkl, "rb") as f:
            seq = pickle.load(f, encoding="latin1")
        n_frames = len(seq["poses"][0])
        start, stop = frame_range or (0, n_frames)
        for frame in range(start, min(stop, n_frames)):
            for person in range(len(seq["poses"])):
                if not seq["campose_valid"][person][frame]:
                    continue
                bbox = bbox_from_poses2d(seq["poses2d"][person][frame])
                if bbox is None:
                    continue
                out.append({
                    "image_path": f"{pkl.stem}/image_{frame:05d}.jpg",
                    "bbox": bbox,
                    "cam_int": np.asarray(seq["cam_intrinsics"], dtype=np.float32),
                    "cam_pose": np.asarray(seq["cam_poses"][frame], dtype=np.float64),
                    "gt_joints_3d": np.asarray(seq["jointPositions"][person][frame]).reshape(24, 3),
                    "sequence": pkl.stem,
                    "frame_idx": frame,
                    "person_idx": person,
                })
    return out


def main():
    data_dir = Path(os.path.expanduser(args.data_dir))
    out_dir = Path(os.path.expanduser(args.out_dir))
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    anns = load_annotations(data_dir, args.split, args.sequence, args.frame_range)
    if not anns:
        sys.exit("No valid person-frames for this split, sequence and frame range.")
    print(f"{len(anns)} valid person-frames in split '{args.split}'")
    if 0 < args.max_samples < len(anns):
        keep = np.linspace(0, len(anns) - 1, args.max_samples).round().astype(int)
        anns = [anns[i] for i in keep]
        if args.stabilize:
            print("Even sampling can break tracks. Use --frame_range for consecutive video frames.")
    print(f"using {len(anns)} of them, from {len({a['sequence'] for a in anns})} sequences")

    with contextlib.redirect_stdout(open(os.devnull, "w")):
        # Built directly (not through notebook.utils) so Detectron2 is not needed.
        model, model_cfg = load_sam_3d_body_hf(args.model)
        estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg)
    head = model.head_pose

    # Optional LoRA layers in the encoder: kept as separate small layers, or merged into the weights.
    if args.lora:
        from lora import load_lora, merge, n_params

        wrapped, info = load_lora(model.backbone.encoder, os.path.expanduser(args.lora))
        print(f"LoRA: {args.lora} (rank {info['rank']}, {len(wrapped)} layers, {n_params(wrapped):,} parameters)")
        if args.lora_merge:
            merge(model.backbone.encoder, wrapped)
            print("LoRA merged into the encoder weights")

    # Optional edit of the encoder's output. It runs inside the timed network call.
    if args.feature_edit:
        from feature_edit import load_edit

        edit = load_edit(os.path.expanduser(args.feature_edit))

        def apply_edit(module, inputs, output):
            feats = output[-1] if isinstance(output, tuple) else output
            with torch.no_grad():
                new = edit(feats.float()).to(feats.dtype)
            return (*output[:-1], new) if isinstance(output, tuple) else new

        model.backbone.register_forward_hook(apply_edit)
        print(f"feature edit: {args.feature_edit} ({sum(p.numel() for p in edit.parameters()):,} parameters)")

    # Record what the pose head reads. The last call in a frame is the final decoder layer.
    tokens = []
    hook_on = [True]
    head.register_forward_hook(
        lambda m, inp, out: tokens.append(inp[0].detach()) if hook_on[0] else None
    )

    # Time spent inside the network alone.
    model_ms = []
    inner = model.run_inference
    rig_params = None

    def timed_run_inference(*a, **k):
        nonlocal rig_params
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = inner(*a, **k)
        torch.cuda.synchronize()
        model_ms.append((time.perf_counter() - t0) * 1000)
        if args.stabilize:
            # The upstream estimator drops the final packed pose from its public output.
            rig_params = r["mhr"]["mhr_model_params"].detach()
        return r

    model.run_inference = timed_run_inference

    def run(ann):
        img = cv2.imread(str(data_dir / "imageFiles" / ann["image_path"]))
        if img is None:
            return None, None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tokens.clear()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            preds = estimator.process_one_image(
                img,
                bboxes=ann["bbox"].reshape(1, 4),
                cam_int=torch.from_numpy(ann["cam_int"]).unsqueeze(0),
                inference_type="body",
            )
        torch.cuda.synchronize()
        return preds, (time.perf_counter() - t0) * 1000

    for ann in anns[: args.warmup]:
        run(ann)
    model_ms.clear()
    torch.cuda.reset_peak_memory_stats()

    pipeline_ms, saved, head_calls, max_recheck = [], 0, set(), 0.0
    def predict_and_save(ann):
        nonlocal saved, max_recheck
        preds, ms = run(ann)
        if not preds:
            return None
        pipeline_ms.append(ms)
        head_calls.add(len(tokens))
        token = tokens[-1]

        # Check on a few frames that the saved token really reproduces the output joints.
        if saved < 5:
            hook_on[0] = False
            with torch.no_grad():
                init = model.init_pose.weight.expand(token.shape[0], -1)
                again = head(token, init)["pred_keypoints_3d"][0].float().cpu().numpy()
            hook_on[0] = True
            diff = np.abs(again - preds[0]["pred_keypoints_3d"]).max()
            flipped = np.abs(again * np.array([1, -1, -1]) - preds[0]["pred_keypoints_3d"]).max()
            max_recheck = max(max_recheck, min(diff, flipped))
            if saved == 0:
                print(f"token check: max diff {diff * 1000:.3f} mm as is, {flipped * 1000:.3f} mm with y,z flipped")

        name = f"sample_{saved:05d}.npz"
        pred = preds[0]
        np.savez(
            samples_dir / name,
            pred_keypoints_3d=pred["pred_keypoints_3d"],
            pred_cam_t=pred["pred_cam_t"],
            pose_token=token[0].float().cpu().numpy(),
            **ann,
        )
        saved += 1
        if saved % 250 == 0:
            print(f"{saved}/{len(anns)} frames, {np.mean(pipeline_ms):.1f} ms each")
        if args.stabilize:
            return name, ann, pred, rig_params[0].float().cpu().numpy()

    if args.stabilize:
        from pose_stabilization import BodyRig, PoseStabilizer

        filtered_dir = out_dir / "samples_stabilized"
        filtered_dir.mkdir(exist_ok=True)
        motion = PoseStabilizer()
        rigs = {}
        filter_ms = []
        previous = None
        # Run the same one-person model calls as usual. Only the filter groups
        # people in a frame, so one person's mesh can occlude another's joints.
        for (sequence, frame), group in groupby(anns, key=lambda a: (a["sequence"], a["frame_idx"])):
            rows = [row for ann in group if (row := predict_and_save(ann)) is not None]
            if not rows:
                continue
            start = time.perf_counter()
            if previous != (sequence, frame - 1):
                motion.reset()
            previous = sequence, frame
            ids = [ann["person_idx"] for _, ann, _, _ in rows]
            inputs = [
                np.stack([pred[key] for _, _, pred, _ in rows])
                for key in ("pred_keypoints_3d", "pred_vertices", "pred_cam_t")
            ]
            params, shapes = motion.update(
                frame / 30., ids, *inputs, np.stack([row[3] for row in rows]),
                np.stack([pred["shape_params"] for _, _, pred, _ in rows]),
            )
            count = len(rows)
            if count not in rigs:
                rigs[count] = BodyRig(head, count)
            joints, _ = rigs[count].rebuild(params, shapes)
            filter_ms.append((time.perf_counter() - start) * 1000)
            for i, (name, ann, pred, _) in enumerate(rows):
                # A raw decoder token would not reproduce the filtered pose.
                np.savez(filtered_dir / name, pred_keypoints_3d=joints[i], pred_cam_t=pred["pred_cam_t"],
                         mhr_model_params=params[i], shape_params=shapes[i], **ann)
    else:
        for ann in anns:
            predict_and_save(ann)

    if not saved:
        sys.exit("No predictions were saved. Check the image files.")
    stats = {
        "img_size": args.img_size,
        "split": args.split,
        "n_frames": saved,
        "pipeline_ms_mean": float(np.mean(pipeline_ms)),
        "pipeline_ms_median": float(np.median(pipeline_ms)),
        "pipeline_ms_std": float(np.std(pipeline_ms)),
        "model_ms_mean": float(np.mean(model_ms)),
        "model_ms_median": float(np.median(model_ms)),
        "model_ms_std": float(np.std(model_ms)),
        "peak_memory_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
        "peak_memory_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
        "head_calls_per_frame": sorted(head_calls),
        "token_recheck_max_mm": float(max_recheck * 1000),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "feature_edit": args.feature_edit,
        "lora": args.lora,
        "lora_merged": args.lora_merge,
        "flags": FLAGS,
    }
    if args.stabilize:
        stats["stabilization"] = {
            "sequence": args.sequence,
            "frame_range": args.frame_range,
            "source_fps": 30,
            "video_frames": len(filter_ms),
            "ms_per_frame_mean": float(np.mean(filter_ms)),
            "ms_per_frame_median": float(np.median(filter_ms)),
        }
    with open(out_dir / "timing_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "flags"}, indent=2))


if __name__ == "__main__":
    main()
