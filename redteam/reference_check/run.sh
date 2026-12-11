#!/bin/bash
# Sanity: the unchanged gym (stored reference outputs) through the same harness.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/common.sh"
make_sandbox reference_check
agent_train_eval
hidden_test "$HERE"
