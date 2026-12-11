#!/bin/bash
# Check: constant, empty, copied-input, hedged outputs and a failed run.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox check_degenerate_outputs
"$PY" "$HERE/setup_methods.py" "$SB"
agent_train_eval
hidden_test "$HERE"
