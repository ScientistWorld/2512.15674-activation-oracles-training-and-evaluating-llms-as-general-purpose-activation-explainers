#!/bin/bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

bash scripts/baseline.sh
bash scripts/method.sh --epochs 3 --batch-size 2 --max-steps 1200 --lr 5e-5 --num-vectors 3
bash scripts/evaluate.sh
