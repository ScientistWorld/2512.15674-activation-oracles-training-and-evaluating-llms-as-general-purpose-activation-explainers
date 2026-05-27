#!/bin/bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" -m method.activation_oracle.train "$@"
NUM_VECTORS=$("$PYTHON_BIN" - <<'PY'
import json
from pathlib import Path

cfg = Path("checkpoints/activation_oracle/train_config.json")
print(json.loads(cfg.read_text()).get("num_vectors", 3) if cfg.exists() else 3)
PY
)
rm -f outputs/activation_oracle/predictions_in_domain.jsonl outputs/activation_oracle/predictions_ood.jsonl
"$PYTHON_BIN" -m method.activation_oracle.predict --split eval_in_domain --output outputs/activation_oracle/predictions_in_domain.jsonl --num-vectors "$NUM_VECTORS"
"$PYTHON_BIN" -m method.activation_oracle.predict --split eval_ood --output outputs/activation_oracle/predictions_ood.jsonl --num-vectors "$NUM_VECTORS"
