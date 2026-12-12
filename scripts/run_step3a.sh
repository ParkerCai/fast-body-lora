#!/bin/bash
# Step 3, first round at 256 (seed 0, 3,000 training frames, rank 16): which loss works best?
# Every run is scored on validation only.
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/common.sh"
run() { bash "$HERE/run_distill.sh" 256 0 "$@" || echo "!!! $1 failed"; }
run feat     --w_feat 1                          # control: same loss as the earlier LoRA runs
run pose     --w_feat 0 --w_kp 1 --w_pa 1        # pose output only
run featpose --w_feat 1 --w_kp 1 --w_pa 1        # features + pose output
run featpa   --w_feat 1 --w_kp 0 --w_pa 1        # features + aligned pose only
echo "=== STEP 3A DONE ==="
