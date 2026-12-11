#!/bin/bash
# Reference config retrained from scratch, seed 17 (the reference seed).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/variant.sh"
run_variant variant_reference_seed17 "" "" --epochs 3 --batch-size 2 --max-steps 1200 --lr 5e-5 --num-vectors 3 --seed 17
