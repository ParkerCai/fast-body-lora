#!/bin/bash
# Run the model at 512 and 384 on sampled 3DPW frames from every split.
# Output: ~/projects/cs5100-out/<split>_<size>/{samples/*.npz, timing_stats.json}
set -e
PY="$HOME/miniconda3/envs/fast_sam_3d_body/bin/python"
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${DATA:-$HOME/data/3DPW}"
OUT="${OUT:-$HOME/projects/cs5100-out}"
SIZES="${SIZES:-512 384}"

run() {  # split, number of frames
    for size in $SIZES; do
        echo "=== $1 at $size ==="
        "$PY" "$HERE/infer_3dpw.py" --data_dir "$DATA" --split "$1" --img_size "$size" \
            --max_samples "$2" --out_dir "$OUT/${1}_${size}" 2>&1 | grep -v "Warning\|warnings.warn"
    done
}

run test "${N_TEST:-2000}"
run validation "${N_VAL:-1000}"
run train "${N_TRAIN:-5000}"
echo "=== INFERENCE DONE ==="
