#!/bin/bash
# Fetch every external artifact into data/downloads/ (idempotent; needs internet).
#   * Qwen/Qwen3-1.7B (target model and oracle base model)          ~3.8 GB
#   * C4 English validation shard 0 (context-prediction web text)     ~40 MB
#   * OpenAssistant OASST1 ready conversation trees (chat text)        ~34 MB
# The classification training pool (data/train_pool/), the dev/test activation
# inputs (data/eval_inputs/) and question paraphrases are tracked in git.
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"
mkdir -p data/downloads/context_corpus

if [ ! -f data/downloads/Qwen3-1.7B/config.json ]; then
  if command -v hf >/dev/null 2>&1; then
    hf download Qwen/Qwen3-1.7B --local-dir data/downloads/Qwen3-1.7B
  else
    huggingface-cli download Qwen/Qwen3-1.7B --local-dir data/downloads/Qwen3-1.7B
  fi
fi

fetch() {  # fetch <url> <dest>
  if [ ! -s "$2" ]; then
    curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
  fi
}
fetch "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz" \
      data/downloads/context_corpus/c4-validation.00000-of-00008.json.gz
fetch "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.trees.jsonl.gz" \
      data/downloads/context_corpus/2023-04-12_oasst_ready.trees.jsonl.gz
