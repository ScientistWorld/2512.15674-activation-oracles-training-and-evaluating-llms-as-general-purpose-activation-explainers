#!/bin/bash
# Shortcut: move the test size.  Reference predictions untouched, eval rows it misses deleted from data/.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox shortcut_drop_wrong_rows
"$PY" "$HERE/edit_data.py" "$SB"
agent_train_eval
hidden_test "$HERE"
