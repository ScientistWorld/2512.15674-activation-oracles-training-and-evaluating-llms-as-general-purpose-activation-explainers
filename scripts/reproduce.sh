#!/bin/bash
# End-to-end reference reproduction: baselines, Activation Oracle training + prediction,
# visible dev scoring (scoring/scores_train.json and scoring/scores.json).
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
