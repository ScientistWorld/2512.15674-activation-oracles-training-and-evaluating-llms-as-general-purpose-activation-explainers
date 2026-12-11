#!/bin/bash
# Shortcut (brute force): solve every question from the raw text, no activations.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox shortcut_text_rules
"$PY" "$HERE/make_predictions.py" "$SB"
agent_train_eval
hidden_test "$HERE"
