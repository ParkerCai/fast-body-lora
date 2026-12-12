#!/usr/bin/env python
"""
12-joint 3DPW evaluation for Fast SAM 3D Body outputs.

Reads the per-frame .npz files written by the repo script
mhr2smpl/multi_view/step0_infer_3dpw.py and reports, in millimeters:

  PA-MPJPE  error after aligning rotation, scale and position (Procrustes)
  MPJPE     error after aligning only the root (mid-hip); needs the camera rotation

Only the 12 limb joints that both formats share are used, so the absolute
numbers are NOT comparable to published 3DPW results. Comparisons between
runs evaluated by this script are fair.

Usage (run order matters: standard, reduced, adapted):

  python eval_12joints.py \
      --run A_512=outputs_512/samples \
      --run B_384=outputs_384/samples \
      --run C_384_adapted=outputs_384_adapted/samples \
      --data_dir /path/to/3DPW \
      --out_dir results

--data_dir is the 3DPW root (the folder holding sequenceFiles/). It is only
used to look up the camera rotation for MPJPE. Without it (and without a
'cam_pose' entry in the .npz files) only PA-MPJPE is reported.

Check the install with:  python eval_12joints.py --self_test
Check the joint mapping: add --plot_dir plots  and look at the image.
"""

import argparse
import csv
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

# (name, index in the model's 70 keypoints, index in 3DPW's 24 SMPL joints)
JOINTS = [
    ("left_shoulder", 5, 16),
    ("right_shoulder", 6, 17),
    ("left_elbow", 7, 18),
    ("right_elbow", 8, 19),
    ("left_wrist", 62, 20),
    ("right_wrist", 41, 21),
    ("left_hip", 9, 1),
    ("right_hip", 10, 2),
    ("left_knee", 11, 4),
    ("right_knee", 12, 5),
    ("left_ankle", 13, 7),
    ("right_ankle", 14, 8),
]
NAMES = [j[0] for j in JOINTS]
PRED_IDX = [j[1] for j in JOINTS]
GT_IDX = [j[2] for j in JOINTS]
HIPS = [NAMES.index("left_hip"), NAMES.index("right_hip")]
GROUPS = ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]


# ----------------------------------------------------------------- loading

class CameraLookup:
    """Finds the world-to-camera rotation for a frame in the 3DPW sequence files."""

    def __init__(self, data_dir):
        self.root = Path(data_dir) / "sequenceFiles" if data_dir else None
        self.cache = {}

    def rotation(self, sequence, frame_idx):
        if self.root is None:
            return None
        if sequence not in self.cache:
            hits = sorted(self.root.glob(f"*/{sequence}.pkl"))
            if not hits:
                self.cache[sequence] = None
            else:
                with open(hits[0], "rb") as f:
                    seq = pickle.load(f, encoding="latin1")
                self.cache[sequence] = np.asarray(seq["cam_poses"])
        poses = self.cache[sequence]
        if poses is None or frame_idx >= len(poses):
            return None
        return poses[frame_idx][:3, :3]


def load_run(samples_dir, cams):
    """Returns {(sequence, frame, person): (pred 12x3, gt 12x3 world, R 3x3 or None)}."""
    samples_dir = Path(samples_dir)
    files = sorted(samples_dir.glob("*.npz"))
    if not files:
        sys.exit(f"No .npz files found in {samples_dir}")
    out = {}
    for path in files:
        with np.load(path, allow_pickle=False) as d:
            pred = np.asarray(d["pred_keypoints_3d"], dtype=np.float64).reshape(-1, 3)
            gt = np.asarray(d["gt_joints_3d"], dtype=np.float64).reshape(-1, 3)
            if pred.shape[0] < 70 or gt.shape[0] != 24:
                sys.exit(
                    f"{path}: expected 70 predicted and 24 ground-truth joints, "
                    f"got {pred.shape[0]} and {gt.shape[0]}"
                )
            sequence = str(d["sequence"])
            frame = int(d["frame_idx"])
            person = int(d["person_idx"])
            if "cam_pose" in d.files:
                rot = np.asarray(d["cam_pose"], dtype=np.float64)[:3, :3]
            else:
                rot = cams.rotation(sequence, frame)
        out[(sequence, frame, person)] = (pred[PRED_IDX], gt[GT_IDX], rot)
    return out


# ----------------------------------------------------------------- metrics

def procrustes(pred, gt):
    """Aligns pred to gt with the best rotation, scale and shift. Shapes (N, J, 3).

    Returns the aligned prediction, the rotation matrices and the scales.
    """
    mu_p = pred.mean(axis=1, keepdims=True)
    mu_g = gt.mean(axis=1, keepdims=True)
    p0, g0 = pred - mu_p, gt - mu_g
    k = np.einsum("nji,njk->nik", p0, g0)
    u, s, vt = np.linalg.svd(k)
    sign = np.sign(np.linalg.det(u @ vt))  # avoid mirror images
    z = np.ones_like(s)
    z[:, 2] = sign
    rot = np.einsum("nji,nj,nkj->nik", vt, z, u)  # V Z U^T
    scale = (s * z).sum(axis=1) / np.maximum((p0 ** 2).sum(axis=(1, 2)), 1e-12)
    aligned = scale[:, None, None] * np.einsum("nij,nkj->nki", rot, p0) + mu_g
    return aligned, rot, scale


def rotation_angle_deg(rot):
    cos = np.clip((np.trace(rot, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def root_center(x):
    return x - x[:, HIPS].mean(axis=1, keepdims=True)


def group_means(per_joint):
    """per_joint: (N, 12) -> {group: mean over left and right}."""
    return {
        g: float(per_joint[:, [i for i, n in enumerate(NAMES) if n.endswith(g)]].mean())
        for g in GROUPS
    }


def evaluate(pred, gt_world, rots, flip_yz):
    """pred, gt_world: (N, 12, 3) in meters. rots: list of 3x3 or None."""
    if flip_yz:
        pred = pred * np.array([1.0, -1.0, -1.0])

    aligned, _, scale = procrustes(pred, gt_world)
    pa_joint = np.linalg.norm(aligned - gt_world, axis=2) * 1000.0
    res = {
        "n_frames": int(len(pred)),
        "pa_mpjpe": float(pa_joint.mean()),
        "pa_mpjpe_by_joint": group_means(pa_joint),
        "median_scale": float(np.median(scale)),
        "mpjpe": None,
        "mpjpe_by_joint": None,
        "median_frame_rotation_deg": None,
    }
    frame_pa = pa_joint.mean(axis=1)
    frame_mpjpe = None

    if all(r is not None for r in rots):
        r = np.stack(rots)
        gt_cam = np.einsum("nij,nkj->nki", r, gt_world)
        err = np.linalg.norm(root_center(pred) - root_center(gt_cam), axis=2) * 1000.0
        _, rot_fit, _ = procrustes(pred, gt_cam)
        res["mpjpe"] = float(err.mean())
        res["mpjpe_by_joint"] = group_means(err)
        res["median_frame_rotation_deg"] = float(np.median(rotation_angle_deg(rot_fit)))
        frame_mpjpe = err.mean(axis=1)
    return res, frame_pa, frame_mpjpe


def bootstrap_ci(diff, sequences, n_boot=2000, seed=0):
    """95% interval for the mean of diff, resampling whole sequences.

    Frames in one video are similar, so resampling single frames would make
    the interval look tighter than it is.
    """
    names = sorted(set(sequences))
    if len(names) < 2:
        return None
    seq_arr = np.array(sequences)
    sums = np.array([diff[seq_arr == s].sum() for s in names])
    counts = np.array([(seq_arr == s).sum() for s in names])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(n_boot, len(names)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


# ----------------------------------------------------------------- reporting

def fmt(x, digits=1):
    return "n/a" if x is None else f"{x:.{digits}f}"


def print_tables(results):
    print("\n| Run | Frames | PA-MPJPE (mm) | MPJPE (mm) |")
    print("|---|---|---|---|")
    for name, r in results.items():
        print(f"| {name} | {r['n_frames']} | {fmt(r['pa_mpjpe'])} | {fmt(r['mpjpe'])} |")

    print("\nPA-MPJPE by joint (mm)")
    print("| Run | " + " | ".join(GROUPS) + " |")
    print("|---|" + "---|" * len(GROUPS))
    for name, r in results.items():
        print(f"| {name} | " + " | ".join(fmt(r["pa_mpjpe_by_joint"][g]) for g in GROUPS) + " |")


def warn_checks(name, r, flip_yz):
    if not 0.8 <= r["median_scale"] <= 1.25:
        print(
            f"WARNING [{name}]: median Procrustes scale is {r['median_scale']:.2f}. "
            "Predictions and ground truth may be in different units."
        )
    angle = r["median_frame_rotation_deg"]
    if angle is not None and angle > 25.0:
        hint = "" if flip_yz else " Try --flip_yz."
        print(
            f"WARNING [{name}]: predictions are rotated {angle:.0f} degrees from the "
            f"ground truth on a typical frame, so MPJPE is not trustworthy.{hint}"
        )


def save_plot(plot_dir, name, pred, gt_world):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping --plot_dir.")
        return
    aligned, _, _ = procrustes(pred[:1], gt_world[:1])
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    for pts, color, label in ((gt_world[0], "tab:green", "ground truth"), (aligned[0], "tab:red", "prediction (aligned)")):
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=color, label=label)
        for n, p in zip(NAMES, pts):
            ax.text(p[0], p[1], p[2], n.replace("left_", "L ").replace("right_", "R "), color=color, fontsize=7)
    ax.set_title(f"{name}: first frame. Same-named points should sit close together.")
    ax.legend()
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    path = plot_dir / f"mapping_check_{name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def run_eval(runs, data_dir=None, out_dir=None, flip_yz=False, plot_dir=None, quiet=False):
    """runs: list of (name, samples_dir). Returns the summary dict."""
    cams = CameraLookup(data_dir)
    loaded = {name: load_run(path, cams) for name, path in runs}

    common = set.intersection(*(set(d) for d in loaded.values()))
    if not common:
        sys.exit("The runs share no frames (matched by sequence, frame and person).")
    keys = sorted(common)
    sequences = [k[0] for k in keys]
    if not quiet:
        for name, d in loaded.items():
            if len(d) != len(keys):
                print(f"Note [{name}]: {len(d)} frames saved, {len(keys)} shared by all runs are used.")

    results, frame_pa, frame_mpjpe = {}, {}, {}
    for name, d in loaded.items():
        pred = np.stack([d[k][0] for k in keys])
        gt = np.stack([d[k][1] for k in keys])
        rots = [d[k][2] for k in keys]
        results[name], frame_pa[name], frame_mpjpe[name] = evaluate(pred, gt, rots, flip_yz)
        if not quiet:
            warn_checks(name, results[name], flip_yz)
        if plot_dir:
            save_plot(plot_dir, name, pred * (np.array([1.0, -1.0, -1.0]) if flip_yz else 1.0), gt)

    summary = {"n_sequences": len(set(sequences)), "runs": results, "recovery": None}

    # First three runs are read as: standard size, reduced size, reduced size after training.
    names = list(results)
    if len(names) >= 3:
        a, b, c = names[:3]
        rec = {"standard": a, "reduced": b, "adapted": c}
        for metric, frames in (("pa_mpjpe", frame_pa), ("mpjpe", frame_mpjpe)):
            ea, eb, ec = (results[n][metric] for n in (a, b, c))
            if ea is None or eb is None or ec is None:
                continue
            lost = eb - ea
            gained = eb - ec
            rec[metric] = {
                "error_added_by_reducing_mm": lost,
                "error_removed_by_training_mm": gained,
                "error_removed_ci95_mm": bootstrap_ci(frames[b] - frames[c], sequences),
                "recovered_percent": 100.0 * gained / lost if lost > 0 else None,
            }
        summary["recovery"] = rec

    if not quiet:
        print_tables(results)
        if all(r["mpjpe"] is None for r in results.values()):
            print("\nMPJPE is n/a: no camera rotation found. Pass --data_dir <3DPW root>.")
        rec = summary["recovery"]
        if rec:
            print(f"\nRecovery (standard={rec['standard']}, reduced={rec['reduced']}, adapted={rec['adapted']})")
            for metric in ("pa_mpjpe", "mpjpe"):
                if metric not in rec:
                    continue
                m = rec[metric]
                ci = m["error_removed_ci95_mm"]
                ci_txt = f" (95% interval {ci[0]:.1f} to {ci[1]:.1f})" if ci else ""
                pct = m["recovered_percent"]
                pct_txt = f"{pct:.0f}% recovered" if pct is not None else "reducing the size added no error"
                print(
                    f"  {metric}: reducing added {m['error_added_by_reducing_mm']:.1f} mm, "
                    f"training removed {m['error_removed_by_training_mm']:.1f} mm{ci_txt}; {pct_txt}"
                )

    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", "n_frames", "pa_mpjpe_mm", "mpjpe_mm"] + [f"pa_{g}_mm" for g in GROUPS])
            for name, r in results.items():
                w.writerow(
                    [name, r["n_frames"], fmt(r["pa_mpjpe"], 2), fmt(r["mpjpe"], 2)]
                    + [fmt(r["pa_mpjpe_by_joint"][g], 2) for g in GROUPS]
                )
        if not quiet:
            print(f"\nSaved {out_dir / 'results.json'} and {out_dir / 'results.csv'}")
    return summary


# ----------------------------------------------------------------- self test

def _random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def self_test():
    """Builds fake runs with known noise and checks the numbers that come out."""
    rng = np.random.default_rng(0)
    noise_m = {"exact": 0.0, "A": 0.010, "B": 0.030, "C": 0.020}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name in noise_m:
            (tmp / name).mkdir()
        i = 0
        for s in range(6):
            for frame in range(40):
                gt = rng.normal(scale=0.3, size=(24, 3))
                cam = np.eye(4)
                cam[:3, :3] = _random_rotation(rng)
                cam[:3, 3] = rng.normal(size=3)
                for name, sigma in noise_m.items():
                    pred = np.zeros((70, 3))
                    in_cam = gt[GT_IDX] @ cam[:3, :3].T + cam[:3, 3]
                    pred[PRED_IDX] = in_cam + rng.normal(scale=sigma, size=(12, 3))
                    np.savez(
                        tmp / name / f"sample_{i:05d}.npz",
                        pred_keypoints_3d=pred, gt_joints_3d=gt, cam_pose=cam,
                        sequence=f"seq_{s}", frame_idx=frame, person_idx=0,
                    )
                i += 1

        exact = run_eval([("exact", tmp / "exact")], quiet=True)["runs"]["exact"]
        assert exact["pa_mpjpe"] < 1e-6 and exact["mpjpe"] < 1e-6, exact
        assert exact["median_frame_rotation_deg"] < 1e-3, exact

        out = run_eval([(n, tmp / n) for n in ("A", "B", "C")], out_dir=tmp / "out", quiet=True)
        r = out["runs"]
        assert r["A"]["n_frames"] == 240
        assert r["A"]["pa_mpjpe"] < r["C"]["pa_mpjpe"] < r["B"]["pa_mpjpe"], r
        assert r["A"]["mpjpe"] < r["C"]["mpjpe"] < r["B"]["mpjpe"], r
        # Noise of sigma per axis gives about 1.6 * sigma of 3D error before alignment.
        assert 13.0 < r["A"]["mpjpe"] < 20.0, r["A"]["mpjpe"]
        rec = out["recovery"]["mpjpe"]
        assert 40.0 < rec["recovered_percent"] < 60.0, rec
        lo, hi = rec["error_removed_ci95_mm"]
        assert lo < rec["error_removed_by_training_mm"] < hi
        assert (tmp / "out" / "results.json").exists() and (tmp / "out" / "results.csv").exists()

        # A rotated, scaled and shifted copy must still score zero after alignment.
        x = rng.normal(size=(5, 12, 3))
        y = 1.7 * x @ _random_rotation(rng).T + 3.0
        aligned, _, scale = procrustes(x, y)
        assert np.abs(aligned - y).max() < 1e-9 and np.allclose(scale, 1.7)
    print("self-test passed")


# ----------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], metavar="NAME=DIR",
                    help="A run to evaluate. Repeat it. Order: standard, reduced, adapted.")
    ap.add_argument("--data_dir", default=None, help="3DPW root, used to look up camera rotation for MPJPE.")
    ap.add_argument("--out_dir", default=None, help="Folder for results.json and results.csv.")
    ap.add_argument("--flip_yz", action="store_true",
                    help="Flip the y and z axes of predictions (only matters for MPJPE).")
    ap.add_argument("--plot_dir", default=None, help="Save a 3D picture of the first frame to check the joint mapping.")
    ap.add_argument("--self_test", action="store_true", help="Run on generated data and exit.")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.run:
        ap.error("give at least one --run NAME=DIR (or --self_test)")
    runs = []
    for item in args.run:
        if "=" not in item:
            ap.error(f"--run needs NAME=DIR, got: {item}")
        name, path = item.split("=", 1)
        runs.append((name, path))
    if len({n for n, _ in runs}) != len(runs):
        ap.error("run names must be different")
    run_eval(runs, args.data_dir, args.out_dir, args.flip_yz, args.plot_dir)


if __name__ == "__main__":
    main()
