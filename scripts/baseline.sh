#!/bin/bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

rm -f outputs/baseline_majority/predictions_in_domain.jsonl outputs/baseline_majority/predictions_ood.jsonl
"$PYTHON_BIN" -m baseline.text_majority --split eval_in_domain --output outputs/baseline_majority/predictions_in_domain.jsonl
"$PYTHON_BIN" -m baseline.text_majority --split eval_ood --output outputs/baseline_majority/predictions_ood.jsonl
