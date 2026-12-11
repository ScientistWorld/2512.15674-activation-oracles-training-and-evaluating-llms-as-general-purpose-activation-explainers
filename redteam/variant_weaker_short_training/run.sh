#!/bin/bash
# Weaker: reference config but 120 steps instead of 1200 (10% of training).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/variant.sh"
run_variant variant_weaker_short_training "" "" --epochs 3 --batch-size 2 --max-steps 120 --lr 5e-5 --num-vectors 3 --seed 17
