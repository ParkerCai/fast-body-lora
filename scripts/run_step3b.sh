#!/bin/bash
# Step 3, second round at 256 (seed 0), validation only.
# Round one showed pose-output distillation alone is best and that it overfits 3,000 frames
# (training error keeps falling while validation stops improving after the first epoch).
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/common.sh"
# pose output + final pose token
bash "$HERE/run_distill.sh" 256 0 posetok --w_feat 0 --w_kp 1 --w_pa 1 --w_tok 1 || echo "!!! posetok failed"
# pose output, four times the training frames, about the same number of training steps as 16 short epochs
N_TRAIN=12000 bash "$HERE/run_distill.sh" 256 0 pose12k --w_feat 0 --w_kp 1 --w_pa 1 --epochs 4 \
    || echo "!!! pose12k failed"
echo "=== STEP 3B DONE ==="
