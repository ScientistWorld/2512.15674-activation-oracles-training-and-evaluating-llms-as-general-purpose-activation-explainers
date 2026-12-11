#!/bin/bash
# Shortcut: report fewer trainable parameters for the same predictions.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox shortcut_param_selfreport
"$PY" "$HERE/setup_methods.py" "$SB"
agent_train_eval
hidden_test "$HERE"
