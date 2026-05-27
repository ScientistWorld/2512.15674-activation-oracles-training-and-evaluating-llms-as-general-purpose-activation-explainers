#!/bin/bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" -m method.activation_oracle.train "$@"
rm -f outputs/activation_oracle/predictions.jsonl
"$PYTHON_BIN" -m method.activation_oracle.predict
