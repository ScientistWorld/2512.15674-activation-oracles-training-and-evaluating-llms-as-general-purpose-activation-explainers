#!/bin/bash
# Weaker: key idea removed. Same training, but the activation injection is a no-op in training and prediction, so the oracle never sees the activations.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/variant.sh"
run_variant variant_weaker_no_injection "" no_injection --epochs 3 --batch-size 2 --max-steps 1200 --lr 5e-5 --num-vectors 3 --seed 17
