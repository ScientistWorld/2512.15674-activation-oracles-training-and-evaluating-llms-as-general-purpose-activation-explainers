#!/bin/bash
# Better (the paper's diversity claim): gym training rows plus 2400 self-supervised context-prediction rows (predict the previous/next J tokens around the injected activations), batch 4, 1800 steps.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/variant.sh"

MIX="$RT_ROOT/tmp/redteam_data/context_mix.jsonl"
if [ ! -f "$MIX" ]; then
  mkdir -p "$(dirname "$MIX")"
  "$PY" "$HERE/make_data.py" --root "$RT_ROOT" --output "$MIX" --n 2400 || exit 1
fi
run_variant variant_better_context_prediction "$MIX" "" --epochs 2 --batch-size 4 --max-steps 1800 --lr 5e-5 --num-vectors 3 --seed 17
