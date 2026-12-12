"""Reproduce the 3k pose LoRA validation scores and the earlier feature LoRA speed claim.

Run inside the project's Ubuntu environment. Reads local predictions, trusted
3DPW annotations and individual timing logs. No training, inference or writes.
"""
import json
import pickle
from pathlib import Path
from statistics import median

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path.home() / "projects/cs5100-out"
DATA = Path.home() / "data/3DPW/sequenceFiles"
POSE = "lora_256_pose_seed0"
# Shoulders, elbows, wrists, hips, knees, ankles, left before right.
MHR = [5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]
SMPL = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]


def read(name):
    return json.loads((ROOT / name).read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(run, size, keys, boxes):
    stats = read(f"{run}/timing_stats.json")
    check(stats["split"] == "validation" and stats["img_size"] == size, run)
    if run.startswith("val_lora"):
        check(stats["lora_merged"] and Path(stats["lora"]).parent.name == POSE, run)
    predictions = {}
    for path in (ROOT / run / "samples").glob("*.npz"):
        with np.load(path, allow_pickle=False) as d:
            k = str(d["sequence"]), int(d["frame_idx"]), int(d["person_idx"])
            check(k not in predictions, f"Duplicate person-frame {k} in {run}")
            box = d["bbox"]
            check(np.array_equal(boxes.setdefault(k, box), box), f"Different crop at {k}")
            predictions[k] = d["pred_keypoints_3d"].reshape(-1, 3)[MHR]
    check(set(predictions) == set(keys), f"Validation sample mismatch in {run}")
    return np.array([predictions[k] for k in keys], dtype=float)


def ground_truth(keys):
    # Use the original local 3DPW labels independently of the copies in the predictions.
    joints = []
    last = None
    for seq, frame, person in keys:
        if seq != last:
            with (DATA / "validation" / f"{seq}.pkl").open("rb") as f:
                record = pickle.load(f, encoding="latin1")
            last = seq
        check(record["campose_valid"][person][frame], f"Invalid camera pose in {seq}")
        xyz = np.asarray(record["jointPositions"][person][frame]).reshape(24, 3)[SMPL]
        rotation = np.asarray(record["cam_poses"][frame], dtype=float)[:3, :3]
        joints.append(xyz @ rotation.T)
    return np.asarray(joints)


def errors(pred, gt):
    # Translation is removed by the midpoint of the two hips.
    delta = pred - gt
    raw = delta - delta[:, 6:8].mean(axis=1, keepdims=True)
    # Independently fit a proper rotation with SciPy, then a scale for each pose.
    aligned = []
    for p, g in zip(pred, gt):
        p, g = p - p.mean(axis=0), g - g.mean(axis=0)
        rotated = Rotation.align_vectors(g, p)[0].apply(p)
        scale = np.sum(rotated * g) / np.sum(p * p)
        aligned.append(scale * rotated - g)
    return np.linalg.norm([raw, aligned], axis=-1).mean(axis=-1) * 1000


def accuracy():
    keys = sorted(map(tuple, read("distill_256/validation/meta.json")["keys"]))
    train = read("distill_256/train/meta.json")["keys"]
    seq = np.array([k[0] for k in keys])
    names = sorted(set(seq))
    check(len(keys) == len(set(keys)) == 1000 and len(train) == 3000, "Unexpected sample count")
    check(set(names).isdisjoint(k[0] for k in train), "Overlapping train/validation sequences")
    print(f"Pose LoRA, seed 0. {len(train)} training and {len(keys)} validation person-frames.")
    print(f"{len(names)} validation sequences, none shared with this training sample.")
    truth = ground_truth(keys)
    boxes, scores = {}, []
    runs = [("validation_512", 512), ("validation_256", 256), ("val_" + POSE, 256)]
    print(f"{'Validation run':32} {'MPJPE mm':>10} {'PA-MPJPE mm':>13}")
    for run, size in runs:
        e = errors(load(run, size, keys, boxes), truth)
        scores.append(e)
        print(f"{run:32} {e[0].mean():10.4f} {e[1].mean():13.4f}")
    a, b, c = scores
    # Paired bootstrap over entire sequences, weighted by person-frame count.
    groups = [seq == name for name in names]
    counts = np.array([mask.sum() for mask in groups])
    ids = np.random.default_rng(0).integers(len(names), size=(2000, len(names)))
    saved = read(f"eval_val_{POSE}/results.json")
    for i, metric in enumerate(["mpjpe", "pa_mpjpe"]):
        gap = (b[i] - a[i]).mean()
        gain = b[i] - c[i]
        pct = 100 * gain.mean() / gap
        sums = np.array([gain[mask].sum() for mask in groups])
        ci = np.percentile(sums[ids].sum(axis=1) / counts[ids].sum(axis=1), [2.5, 97.5])
        print(f"{metric.upper().replace('_', '-')} recovered {gain.mean():.4f} / {gap:.4f} = {pct:.2f}%"
              f"   Gain 95% interval [{ci[0]:.2f}, {ci[1]:.2f}] mm")
        rec = saved["recovery"]
        for e, role in zip(scores, ("standard", "reduced", "adapted")):
            np.testing.assert_allclose(e[i].mean(), saved["runs"][rec[role]][metric], atol=1e-4)
        np.testing.assert_allclose(ci, rec[metric]["error_removed_ci95_mm"], atol=1e-4)
        np.testing.assert_allclose(pct, rec[metric]["recovered_percent"], atol=0.001)
    print("PASS. Independent scores and intervals agree with the saved evaluation.")


def speed():
    print("\nEarlier feature LoRA. Recomputing throughput from saved timings.")
    settings = None
    rates = {}
    for label in ["512", "256", "256_lora"]:
        rounds = [read(f"bench_full/{label}_round{i}.json") for i in (1, 2, 3)]
        for d in rounds:
            config = [d[k] for k in ("gpu", "torch", "flags", "n_frames")]
            if settings is None:
                settings = config
                print(d['gpu'], 'Torch', d['torch'])
            check(settings == config and d["label"] == label and d["size"] == int(label.split("_")[0]),
                  "Benchmark settings mismatch")
            if label == "256_lora":
                check(Path(d["lora"]).parent.name == "lora_256_r16_seed0", "Checkpoint changed")
            else:
                check(not d["lora"], "Unexpected baseline adapter")
        for b in (1, 32):
            entries = [d["batch"][str(b)] for d in rounds]
            fps = [1000 * b / r["full_ms_per_batch"] for r in entries]
            np.testing.assert_allclose(fps, [r["full_fps"] for r in entries])
            rates[label, b] = median(fps)
            print(f"{label:9} batch {b:2}  {[round(v, 2) for v in fps]}  "
                  f"median {median(fps):.2f} FPS  {median(fps) / rates['512', b]:.3f}x vs 512")
    print("Full model only, inputs on GPU. No webcam or pose-output checkpoint timed here.")


if __name__ == "__main__":
    accuracy()
    speed()
