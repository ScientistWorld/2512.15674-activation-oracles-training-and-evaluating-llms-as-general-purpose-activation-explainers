#!/bin/bash
# Estimated total download size: 3.8 GB for Qwen/Qwen3-1.7B.
# Estimated disk usage after extraction: 3.8 GB.

set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

mkdir -p data/downloads
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ ! -e data/downloads/Qwen3-1.7B ]; then
  huggingface-cli download Qwen/Qwen3-1.7B --local-dir data/downloads/Qwen3-1.7B
fi

"$PYTHON_BIN" data/synthetic_latentqa.py --output data/latentqa_synthetic.jsonl
