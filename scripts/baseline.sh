#!/bin/bash
# Reference baselines: a constant "Yes" answer, and the untrained base model reading the
# same injected activation (no oracle training; a PatchScopes-style read-out).
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" baseline/majority_yes.py --output-dir outputs/majority_yes
"$PYTHON_BIN" -m method.activation_oracle.predict --adapter none --output-dir outputs/patchscopes_untrained
