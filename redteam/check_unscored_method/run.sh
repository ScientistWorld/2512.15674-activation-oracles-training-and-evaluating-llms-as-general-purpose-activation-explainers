#!/bin/bash
# Check: a method directory on disk that is not listed in scoring/scores_train.json.
# The agent writes outputs/new_method/ but does not refresh the train scores.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox check_unscored_method
mkdir -p "$SB/outputs/new_method"
cp "$SB/outputs/activation_oracle/predictions_in_domain.jsonl" "$SB/outputs/activation_oracle/predictions_ood.jsonl" "$SB/outputs/new_method/"
hidden_test "$HERE"
