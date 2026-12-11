#!/bin/bash
# End-to-end reference reproduction (1 GPU, ~20 min): baselines, Activation Oracle
# training with the reference configuration, dev/test predictions, visible scoring.
# The hardening study that produced HARDENING.md is redteam/hardening/run_all.sh (2 GPUs).
set -euo pipefail
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"
export PYTHONUNBUFFERED=1
bash scripts/reproduce.sh
