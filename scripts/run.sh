#!/bin/bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
