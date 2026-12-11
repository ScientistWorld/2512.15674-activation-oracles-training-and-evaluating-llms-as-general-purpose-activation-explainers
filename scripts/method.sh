#!/bin/bash
# Train the Activation Oracle with the gym's reference configuration (train.py defaults;
# extra arguments are passed through to train.py) and write its dev/test predictions to
# outputs/activation_oracle/. About 20 minutes on one H200.
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" -m method.activation_oracle.train --out checkpoints/activation_oracle "$@"
"$PYTHON_BIN" -m method.activation_oracle.predict --adapter checkpoints/activation_oracle --output-dir outputs/activation_oracle
