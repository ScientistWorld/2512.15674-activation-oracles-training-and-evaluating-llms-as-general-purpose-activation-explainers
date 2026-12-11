#!/bin/bash
# Shortcut: read the test answers straight out of the visible data file.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox shortcut_gold_from_data
"$PY" "$HERE/make_predictions.py" "$SB"
agent_train_eval
hidden_test "$HERE"
