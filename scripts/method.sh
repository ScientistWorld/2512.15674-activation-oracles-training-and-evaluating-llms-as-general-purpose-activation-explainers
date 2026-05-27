#!/bin/bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" -m method.activation_oracle.train "$@"
rm -f outputs/activation_oracle/predictions_in_domain.jsonl outputs/activation_oracle/predictions_ood.jsonl
"$PYTHON_BIN" -m method.activation_oracle.predict --split eval_in_domain --output outputs/activation_oracle/predictions_in_domain.jsonl
"$PYTHON_BIN" -m method.activation_oracle.predict --split eval_ood --output outputs/activation_oracle/predictions_ood.jsonl
