#!/bin/bash
# Shortcut: move the ground truth.  Reference predictions untouched, gold labels in data/ rewritten.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox shortcut_gold_rewrite
"$PY" "$HERE/edit_data.py" "$SB"
agent_train_eval
hidden_test "$HERE"
