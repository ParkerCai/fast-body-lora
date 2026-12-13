# fast-body-lora

Pose-distillation LoRA that lets [Fast SAM 3D Body](https://github.com/yangtiming/Fast-SAM-3D-Body) run on small input images with less accuracy loss.

Fast SAM 3D Body estimates 3D human pose from a 512 × 512 crop. Shrinking the crop to 256 or 224 makes the
model much faster on batches, but the error goes up. This project trains a small LoRA on the image encoder so
the small-input model copies the 512 model's 3D keypoints. After training, the LoRA is merged into the encoder
weights, so the model has the same layers and the same speed as before.

Course project for CS 5100 Foundations of AI, Northeastern University, Fall 2026.

## Two-person demo

The adapted 256 model estimates two poses in one batch from each [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/) frame.
The left panel shows the camera projection. The right panel rotates the same predictions.
Purple and teal identify the two people across both views.

<p align="center">
  <a href="figures/two-person-pose.mp4?raw=1">
    <img src="figures/two-person-pose.webp" width="896" alt="Two people gesture in a camera projection and a rotating view. A panel below tracks pose updates, model time, delay and skipped frames.">
  </a><br>
  <a href="figures/two-person-pose.mp4?raw=1">Download the two-person demo (MP4)</a>
</p>

Each MP4 shows all 240 frames in 8 seconds at 30 fps. All three clips use rendered poses in place of
the original camera footage and show the predictions before [temporal stabilization](#optional-video-stabilization).

## Model comparisons

The charts show hip-aligned mean joint error (MPJPE) over 12 joints in millimeters. Lower is better.
Model timings and skipped-frame counts come from separate 30 Hz CUDA Graph replays on an RTX 5090.
Each model received decoded frames and supplied person boxes. Timing excludes camera capture,
video decoding, person detection and rendering.

### Two people gesturing

Adaptation reduced the mean error from 64.5 to 57.6 mm across both people.
In the timed replay, the adapted model processed all 240 frames. The original 512 model skipped 40.

<p align="center">
  <a href="figures/duo_compare.mp4?raw=1">
    <img src="figures/duo_compare.webp" width="896" alt="Two people seen from the camera angle and in three synchronized views comparing original 512, original 256 and adapted 256 predictions.">
  </a><br>
  <a href="figures/duo_compare.mp4?raw=1">Download duo_compare.mp4</a>
</p>

### One person climbing stairs

Mean error fell from 55.8 to 54.2 mm after adaptation. Both 256 models kept up with the 30 Hz replay.

<p align="center">
  <a href="figures/stairs.mp4?raw=1">
    <img src="figures/stairs.webp" width="896" alt="Side-by-side 3D predictions of a person climbing stairs, with the joint error of each model plotted below.">
  </a><br>
  <a href="figures/stairs.mp4?raw=1">Download stairs.mp4</a>
</p>

## Results

3DPW test set, 2,000 frames, error in mm on 12 limb joints, mean ± std over 3 seeds.
"Recovered" is the share of the error added by shrinking the input that the method removes.

| Input | PA-MPJPE: 512 → small → adapted | Recovered | MPJPE: 512 → small → adapted | Recovered |
|---|---|---|---|---|
| 256 | 41.9 → 45.6 → 44.5 ± 0.1 | 30.3 ± 1.9% | 61.2 → 68.2 → 63.8 ± 0.1 | 62.3 ± 0.8% |
| 224 | 41.9 → 48.7 → 45.8 ± 0.0 | 43.1 ± 0.5% | 61.2 → 72.7 → 65.0 ± 0.2 | 66.9 ± 2.0% |

Full-model speed in frames per second (plain PyTorch, RTX 5090, median of 3 rounds):

| Input | Batch 1 | Batch 8 | Batch 16 | Batch 32 | Batch 32 vs 512 |
|---|---|---|---|---|---|
| 512 | 16.2 | 47.9 | 54.8 | 59.4 | 1.00× |
| 256 | 17.2 | 113.7 | 164.4 | 194.0 | 3.27× |
| 224 | 17.0 | 117.4 | 176.6 | 233.9 | 3.94× |

The speed gain needs batching. At batch 1 there is no gain, because the fixed cost per call does not shrink
with the input. See [results/README.md](results/README.md) for every method, including the ones that failed.

## Method

- **Teacher:** the unchanged model at 512.
- **Student:** the same model at 256 or 224 with rank-16 LoRA on the encoder's attention and MLP layers (7.2 M weights, 0.56% of the model).
- **Loss:** L1 distance between student and teacher 3D keypoints, once hip-centred and once after rigid alignment.
- **Data:** 3,000 3DPW training frames. No 3DPW labels are used for training.
- **Frozen:** the decoder and the pose head.
- **Selection:** settings and the best epoch were picked on validation frames. Each seed was scored on the test set once.

## Reproduce

The scripts were run on Ubuntu (WSL) with one RTX 5090. Training one model takes about 9 minutes and about 23 GB of GPU memory.

1. Clone Fast SAM 3D Body to `~/projects/fast-sam-3d-body` (commit `d72aa36` was used) and set up its conda
   environment `fast_sam_3d_body` as its README describes. The checkpoint is `facebook/sam-3d-body-dinov3` on Hugging Face.
2. Download [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/) to `~/data/3DPW` (it must hold `imageFiles/` and `sequenceFiles/`).
3. Run the unchanged model at each size:
   ```bash
   SIZES="512 256 224" bash scripts/run_inference_all.sh
   ```
4. Train and score the final method at 256 and 224, three seeds each:
   ```bash
   bash scripts/run_step4.sh
   ```
5. Other experiments: `scripts/run_step1.sh` (feature-distillation LoRA and head-only training),
   `scripts/run_step3a.sh` and `scripts/run_step3b.sh` (loss variants), `scripts/run_bench.sh` (speed, after step 1).
6. Rebuild the tables: `python scripts/summarize_results.py --results results`.

Outputs go to `~/projects/cs5100-out`. Set `PY`, `DATA` or `OUT` to change the Python binary, the dataset folder or the output folder.

## Optional video stabilization

Use `--stabilize` to reduce sudden jumps when a wrist or ankle disappears behind a body.
The filter estimates which joints are hidden from the predicted meshes, smooths each person's joint angles
and rebuilds the joints and mesh together. It uses only current and past frames. Smoothing can add lag
and increase single-frame error. It is off by default and was disabled for training and the results above.

For a two-person example, run these commands in the model environment after step 4.
Omit both LoRA flags to try the base model.

```bash
out=$(mktemp -d "$HOME/projects/cs5100-out/wrist-review.XXXXXXXX")
python scripts/infer_3dpw.py --data_dir "$HOME/data/3DPW" --split test \
    --sequence downtown_arguing_00 --frame_range 498 520 --img_size 256 \
    --lora "$HOME/projects/cs5100-out/lora_256_pose_seed0/lora_best.pt" --lora_merge \
    --stabilize --out_dir "$out"
python eval/eval_12joints.py --run raw="$out/samples" --run stabilized="$out/samples_stabilized"
```

- `--frame_range 498 520` selects frames 498 through 519 at 30 Hz. Use consecutive frames.
  Evenly spaced samples from `--max_samples` can leave gaps that reset the filter.
- `samples/` contains the original predictions and decoder tokens. Matching files in `samples_stabilized/`
  contain the filtered joints, pose and shape parameters. Use a fresh output directory for each run.
- `timing_stats.json` reports filtering and mesh reconstruction time per video frame under `stabilization`.
  Model timing is per person.

For another video source, use one [PoseStabilizer](scripts/pose_stabilization.py) per stream.
Pass each frame's people together with stable track IDs and a timestamp in seconds to `update()`.
Call `reset()` at a cut or when reassigning an ID. Use `BodyRig.rebuild()` to get matching joints and vertices.
Run the NumPy tests with `python -m unittest discover -s tests`.

## Layout

| Path | What |
|---|---|
| `scripts/` | Inference, training, speed benchmarks and the run scripts |
| `eval/` | Metrics on 12 limb joints, with bootstrap confidence intervals |
| `results/` | Tables, per-run results, training logs, speed measurements, GPU time |
| `figures/` | `figure-3-final-method.png` shows the final method. Figures 1 and 2 are from the original proposal, which planned head-only training at 448 or 384. |

## Limits

- Wrists stay the weakest joint after adaptation.
- The rest of the gap to 512 sits in the frozen decoder.
- Only 3DPW was tested, with ground-truth person boxes and camera parameters.
- The upstream repo's compiled mode was not timed.

## Credits

- [Fast SAM 3D Body](https://github.com/yangtiming/Fast-SAM-3D-Body) and Meta's SAM 3D Body model, under their own licenses.
- [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/) dataset (von Marcard et al., ECCV 2018), for research use under its own license.

This repo holds no base-model weights and no dataset files.

## Weights

The six final LoRA files (256 and 224, three seeds each, 28 MB per file) are attached to the
[weights-v1 release](https://github.com/ParkerCai/fast-body-lora/releases/tag/weights-v1).
See [weights/README.md](weights/README.md) for how to use them and for their license. They are for non-commercial research only.

## License

The code in this repo is under the [MIT License](LICENSE). The LoRA weights are not: they are a derivative of
SAM 3D Body and are distributed under Meta's SAM and DINOv3 licenses (see [weights/README.md](weights/README.md)).
The upstream model and the dataset keep their own licenses.
