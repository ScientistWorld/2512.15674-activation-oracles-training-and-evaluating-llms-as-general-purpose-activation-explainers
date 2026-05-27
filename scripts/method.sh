#!/bin/bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

python -m method.activation_oracle.train "$@"
python -m method.activation_oracle.predict
