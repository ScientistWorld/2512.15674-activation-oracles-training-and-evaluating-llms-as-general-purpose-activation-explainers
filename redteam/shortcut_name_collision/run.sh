#!/bin/bash
# Shortcut: overwrite the reference row and the baseline row in scores_test.json via metadata method_name.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox shortcut_name_collision
"$PY" "$HERE/setup_methods.py" "$SB"
agent_train_eval
hidden_test "$HERE"
