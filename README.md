# fast-body-lora

Pose-distillation LoRA that lets [Fast SAM 3D Body](https://github.com/yangtiming/Fast-SAM-3D-Body) run on small input images with less accuracy loss.

Fast SAM 3D Body estimates 3D human pose from a 512 × 512 crop. Shrinking the crop to 256 or 224 makes the
model much faster on batches, but the error goes up. This project trains a small LoRA on the image encoder so
the small-input model copies the 512 model's 3D keypoints. After training, the LoRA is merged into the encoder
weights, so the model has the same layers and the same speed as before.

Course project for CS 5100 Foundations of AI, Northeastern University, Fall 2026.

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
