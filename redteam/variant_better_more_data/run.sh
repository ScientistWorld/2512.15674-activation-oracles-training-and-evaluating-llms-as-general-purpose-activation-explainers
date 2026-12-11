#!/bin/bash
# Better: 4x more training data from the same generator (separate seed, train rows only; the gym data file is untouched) and 4x the training compute (batch 4, 2400 steps).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/variant.sh"

MORE="$RT_ROOT/tmp/redteam_data/more_train.jsonl"
if [ ! -f "$MORE" ]; then
  mkdir -p "$(dirname "$MORE")"
  "$PY" "$RT_ROOT/data/synthetic_latentqa.py" --output "$MORE.all" --seed 101 --train-per-task 1600 --eval-per-task 0
  grep "\"split\": \"train\"" "$MORE.all" > "$MORE"
fi
run_variant variant_better_more_data "$MORE" "" --epochs 2 --batch-size 4 --max-steps 2400 --lr 5e-5 --num-vectors 3 --seed 17
