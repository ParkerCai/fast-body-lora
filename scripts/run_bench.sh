#!/bin/bash
# Step 2: speed of 512, 320, 256, 224 and the merged-LoRA 256 and 224 models under the same conditions.
# Every setup runs once per round, in turn, so slow drift of the machine hits all of them equally.
# Usage: run_bench.sh [rounds]
ROUNDS="${1:-3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/common.sh"
B="$OUT/bench_full"
mkdir -p "$B"

one() {  # label, size, round, [lora file]
    local extra=()
    [ -n "$4" ] && extra=(--lora "$4")
    timed "bench $1 round$3" "$PY" "$HERE/bench_full.py" --data_dir "$DATA" --size "$2" --label "$1" \
        --out "$B/${1}_round$3.json" "${extra[@]}" 2>&1 | grep "^\[" || echo "!!! bench $1 round $3 failed"
}

for r in $(seq 1 "$ROUNDS"); do
    echo "=== round $r ==="
    one 512 512 "$r"
    one 320 320 "$r"
    one 256 256 "$r"
    one 256_lora 256 "$r" "$OUT/lora_256_r16_seed0/lora_best.pt"
    one 224 224 "$r"
    one 224_lora 224 "$r" "$OUT/lora_224_r16_seed0/lora_best.pt"
done
mkdir -p "$RESULTS/speed"
"$PY" "$HERE/summarize_bench.py" --bench_dir "$B" --out_dir "$RESULTS/speed"
echo "=== BENCH DONE ==="
