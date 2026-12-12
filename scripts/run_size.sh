#!/bin/bash
# Full pipeline for one reduced input size: inference on every split, head training, A/B/C scoring.
# Usage: run_size.sh 256 [seed]
# Needs the 512 runs (test_512, validation_512, train_512) to exist already.
set -e
SIZE="$1"
SEED="${2:-0}"
PY="$HOME/miniconda3/envs/fast_sam_3d_body/bin/python"
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${DATA:-$HOME/data/3DPW}"
OUT="${OUT:-$HOME/projects/cs5100-out}"

infer() {  # split, number of frames
    if [ -f "$OUT/${1}_${SIZE}/timing_stats.json" ]; then
        echo "--- $1 at $SIZE: already done"
        return
    fi
    echo "--- $1 at $SIZE"
    "$PY" "$HERE/infer_3dpw.py" --data_dir "$DATA" --split "$1" --img_size "$SIZE" \
        --max_samples "$2" --out_dir "$OUT/${1}_${SIZE}" 2>&1 \
        | grep -E "using |token check|pipeline_ms_mean|model_ms_mean|peak_memory_allocated|Error|Traceback" || true
    [ -f "$OUT/${1}_${SIZE}/timing_stats.json" ] || { echo "inference failed for $1 at $SIZE"; exit 1; }
}

infer validation "${N_VAL:-1000}"
infer test "${N_TEST:-2000}"
infer train "${N_TRAIN:-5000}"

echo "--- train head at $SIZE (seed $SEED)"
"$PY" "$HERE/train_head.py" \
    --student_train "$OUT/train_$SIZE" --teacher_train "$OUT/train_512" \
    --student_val "$OUT/validation_$SIZE" --teacher_val "$OUT/validation_512" \
    --apply test="$OUT/test_$SIZE" --seed "$SEED" \
    --out_dir "$OUT/adapted_${SIZE}_seed$SEED" 2>&1 \
    | grep -E "^training|^train frames|^validation PA|^student-to-teacher|\*$|^best epoch|^wrote|WARNING|Error|Traceback"

echo "--- A vs B vs C on test at $SIZE"
"$PY" "$HERE/../eval/eval_12joints.py" \
    --run A_512="$OUT/test_512/samples" \
    --run "B_$SIZE=$OUT/test_$SIZE/samples" \
    --run "C_${SIZE}_adapted=$OUT/adapted_${SIZE}_seed$SEED/test/samples" \
    --out_dir "$OUT/eval_${SIZE}_seed$SEED"
echo "=== SIZE $SIZE DONE ==="
