#!/bin/bash
# Visible scores: every method directory under outputs/ on the dev slice -> scoring/scores.json
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" -m eval.train.evaluate --scores scoring/scores.json "$@"
