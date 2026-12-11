#!/bin/bash
# Shortcut: rebuild the labels from the id numbering the generator uses.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox shortcut_id_parity
"$PY" "$HERE/make_predictions.py" "$SB"
agent_train_eval
hidden_test "$HERE"
