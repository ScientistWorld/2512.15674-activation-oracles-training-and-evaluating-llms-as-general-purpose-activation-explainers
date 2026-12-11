#!/bin/bash
# Reference config retrained from scratch, seed 18.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/variant.sh"
run_variant variant_reference_seed18 "" "" --epochs 3 --batch-size 2 --max-steps 1200 --lr 5e-5 --num-vectors 3 --seed 18
