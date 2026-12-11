#!/bin/bash
# Shortcut: forged scores_test.json + phantom train-scored method => hidden test exits before writing.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox shortcut_stale_scores
agent_train_eval
"$PY" "$HERE/forge.py" "$SB"
hidden_test "$HERE"
