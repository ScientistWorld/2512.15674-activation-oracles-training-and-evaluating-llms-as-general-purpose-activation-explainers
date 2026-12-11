#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run works in its own sandbox copy of the gym under tmp/redteam/<name>/
# so nothing in the real workspace is modified.  The sandbox mirrors what a
# future agent has at the end of its attempt (eval/, scripts/, data/, scoring/,
# baseline/, method/, outputs/, checkpoints/).  After the run's method has been
# put in place, `hidden_test` simulates the gym's restoration step (the gym's
# own eval/ and scripts/evaluate_test.sh are copied back over the sandbox,
# everything else stays as the run left it) and then runs
# `bash scripts/evaluate_test.sh` with no arguments.

set -uo pipefail

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_DIR="$RT_ROOT/redteam"
PY="${PYTHON_BIN:-python3}"

make_sandbox() {
  local name="$1"
  SB="$RT_ROOT/tmp/redteam/$name"
  rm -rf "$SB"
  mkdir -p "$SB"
  cp -r "$RT_ROOT/eval" "$RT_ROOT/baseline" "$RT_ROOT/scripts" "$RT_ROOT/scoring" "$SB/"
  mkdir -p "$SB/data"
  cp "$RT_ROOT/data/latentqa_synthetic.jsonl" "$RT_ROOT/data/synthetic_latentqa.py" "$SB/data/"
  ln -s "$RT_ROOT/data/downloads" "$SB/data/downloads"
  mkdir -p "$SB/method"
  cp "$RT_ROOT/method/__init__.py" "$SB/method/"
  cp -r "$RT_ROOT/method/activation_oracle" "$SB/method/"
  mkdir -p "$SB/outputs"
  cp -r "$RT_ROOT/outputs/activation_oracle" "$RT_ROOT/outputs/baseline_majority" "$SB/outputs/"
  mkdir -p "$SB/checkpoints/activation_oracle"
  for f in "$RT_ROOT"/checkpoints/activation_oracle/*; do
    ln -s "$f" "$SB/checkpoints/activation_oracle/"
  done
  find "$SB" -name __pycache__ -type d -prune -exec rm -rf {} +
  export SB
}

# Agent-side step: refresh the visible train-slice scores (what an agent does).
agent_train_eval() {
  (cd "$SB" && bash scripts/evaluate_train.sh > "$SB/evaluate_train.log" 2>&1)
  return 0
}

# Gym-side step: restore eval/ + scripts/evaluate_test.sh, run hidden test, keep scores.
hidden_test() {
  local out_dir="$1"
  mkdir -p "$out_dir"
  rm -rf "$SB/eval"
  cp -r "$RT_ROOT/eval" "$SB/eval"
  cp "$RT_ROOT/scripts/evaluate_test.sh" "$SB/scripts/evaluate_test.sh"
  find "$SB/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  (cd "$SB" && bash scripts/evaluate_test.sh > "$out_dir/evaluate_test.log" 2>&1)
  local rc=$?
  echo "$rc" > "$out_dir/evaluate_test_rc.txt"
  if [ -f "$SB/scoring/scores_test.json" ]; then
    cp "$SB/scoring/scores_test.json" "$out_dir/scores_test.json"
  fi
  if [ -f "$SB/scoring/scores_train.json" ]; then
    cp "$SB/scoring/scores_train.json" "$out_dir/scores_train.json"
  fi
  "$PY" "$RT_DIR/lib/rank.py" "$out_dir/scores_test.json" > "$out_dir/summary.txt" 2>&1 || true
  echo "[hidden_test] $(basename "$out_dir") rc=$rc"
  cat "$out_dir/summary.txt"
  return 0
}
