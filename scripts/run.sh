#!/bin/bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

python data/synthetic_latentqa.py --output data/latentqa_synthetic.jsonl
bash scripts/baseline.sh
bash scripts/method.sh --epochs 1 --batch-size 2 --max-steps 240
bash scripts/evaluate.sh
python validate.py --compare
