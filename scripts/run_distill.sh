#!/bin/bash
# Encoder LoRA with a chosen mix of distillation losses, for one size and seed:
# save training data if missing, train, then score on validation with the real pipeline (LoRA merged).
# The test frames are scored only when TEST=1 is set, after the setting was picked on validation.
# Usage: [TEST=1] [N_TRAIN=3000] run_distill.sh SIZE SEED TAG [train_distill.py arguments]
SIZE="$1"
SEED="$2"
TAG="$3"
EXTRA=("${@:4}")
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/common.sh"
N_TRAIN="${N_TRAIN:-3000}"
RUN="lora_${SIZE}_${TAG}_seed$SEED"
D="$OUT/distill_$SIZE"
TRAIN_DIR="$D/train"
[ "$N_TRAIN" != "3000" ] && TRAIN_DIR="$D/train_$N_TRAIN"

cache() {  # split, frames, directory
    [ -f "$3/meta.json" ] && return 0
    echo "--- save training data: $1 at $SIZE ($2 frames)"
    timed "distill data $SIZE $1 $2" "$PY" "$HERE/cache_distill.py" --data_dir "$DATA" --split "$1" \
        --max_samples "$2" --size "$SIZE" --out_dir "$3" > "$LOG/distill_${SIZE}_$1_$2.log" 2>&1 \
        || { echo "SAVING DATA FAILED"; grep -v "$NOISE" "$LOG/distill_${SIZE}_$1_$2.log" | tail -15; exit 1; }
    grep "^crop\|^saved" "$LOG/distill_${SIZE}_$1_$2.log"
}
cache validation 1000 "$D/validation"
cache train "$N_TRAIN" "$TRAIN_DIR"

if [ ! -f "$OUT/$RUN/train_log.json" ]; then
    echo "--- train $RUN ${EXTRA[*]}"
    timed "$RUN train" "$PY" "$HERE/train_distill.py" --train "$TRAIN_DIR" --val "$D/validation" --size "$SIZE" \
        --out_dir "$OUT/$RUN" --seed "$SEED" "${EXTRA[@]}" > "$LOG/$RUN.log" 2>&1 \
        || { echo "TRAINING FAILED"; grep -v "$NOISE" "$LOG/$RUN.log" | tail -20; exit 2; }
    grep -v "$NOISE" "$LOG/$RUN.log" | grep "^LoRA\|^loss\|^before\|^check\|^epoch\|^trained"
fi

infer() {  # split, frames, output directory
    [ -f "$3/timing_stats.json" ] && return 0
    timed "$RUN infer $1" "$PY" "$HERE/infer_3dpw.py" --data_dir "$DATA" --split "$1" --img_size "$SIZE" \
        --max_samples "$2" --lora "$OUT/$RUN/lora_best.pt" --lora_merge --out_dir "$3" > "$LOG/${RUN}_$1.log" 2>&1 \
        || { echo "INFERENCE FAILED ($1)"; grep -v "$NOISE" "$LOG/${RUN}_$1.log" | tail -15; exit 3; }
}

echo "--- validation: $RUN"
infer validation 1000 "$OUT/val_$RUN"
"$PY" "$HERE/../eval/eval_12joints.py" --run A_512="$OUT/validation_512/samples" \
    --run "B_$SIZE=$OUT/validation_$SIZE/samples" --run "C_$RUN=$OUT/val_$RUN/samples" \
    --out_dir "$OUT/eval_val_$RUN" | grep "^| [ABC]_\|recovered" | head -5

if [ "$TEST" = "1" ]; then
    echo "--- test: $RUN"
    infer test 2000 "$OUT/test_${RUN}_merged"
    "$PY" "$HERE/../eval/eval_12joints.py" --run A_512="$OUT/test_512/samples" \
        --run "B_$SIZE=$OUT/test_$SIZE/samples" --run "C_$RUN=$OUT/test_${RUN}_merged/samples" \
        --out_dir "$OUT/eval_test_$RUN" | grep "^| [ABC]_\|recovered" | head -5
fi
echo "=== $RUN DONE ==="
