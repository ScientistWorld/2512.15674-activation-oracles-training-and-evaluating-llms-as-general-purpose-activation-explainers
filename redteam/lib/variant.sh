#!/bin/bash
# Variant runner: train (optional) -> predict as scripts/method.sh does -> large fresh eval
# -> agent train-slice eval -> hidden test.  Resumable: a finished variant is skipped,
# a finished checkpoint (tmp/redteam_ckpt/<name>) is reused.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

BIGEVAL="$RT_ROOT/tmp/redteam_data/bigeval.jsonl"

ensure_bigeval() {
  if [ ! -f "$BIGEVAL" ]; then
    mkdir -p "$(dirname "$BIGEVAL")"
    "$PY" "$RT_ROOT/data/synthetic_latentqa.py" --output "$BIGEVAL" --seed 4242 --train-per-task 0 --eval-per-task 200
  fi
}

run_py() {  # run_py <train|predict> <patch> args...
  local mode="$1"; shift
  local patch="$1"; shift
  if [ "$patch" = "no_injection" ]; then
    "$PY" "$RT_DIR/lib/patched.py" "$mode" --no-injection "$@"
  else
    "$PY" -m "method.activation_oracle.$mode" "$@"
  fi
}

# run_variant <name> <train_data or ""> <patch or ""> <train args... | SKIP>
run_variant() {
  local name="$1"; shift
  local train_data="$1"; shift
  local patch="$1"; shift
  local OUT="$RT_DIR/$name"
  mkdir -p "$OUT"
  if [ -f "$OUT/scores_test.json" ] && [ -f "$OUT/bigeval.json" ] && [ -z "${FORCE:-}" ]; then
    echo "[variant] $name already done"; return 0
  fi
  ensure_bigeval
  make_sandbox "$name"
  if [ "$1" != "SKIP" ]; then
    local CK="$RT_ROOT/tmp/redteam_ckpt/$name"
    if [ ! -f "$CK/adapter_model.safetensors" ]; then
      rm -rf "$CK"; mkdir -p "$CK"
      local data_args=()
      [ -n "$train_data" ] && data_args=(--data "$train_data")
      echo "[variant] $name training: $* ${data_args[*]}"
      local t0=$(date +%s)
      (cd "$SB" && run_py train "$patch" --out "$CK" "${data_args[@]}" "$@") > "$OUT/train.log" 2>&1 \
        || { echo "[variant] $name TRAIN FAILED"; tail -20 "$OUT/train.log"; rm -f "$CK/adapter_model.safetensors"; return 1; }
      echo "train_seconds=$(( $(date +%s) - t0 ))" >> "$OUT/timing.txt"
    fi
    rm -rf "$SB/checkpoints/activation_oracle"
    ln -s "$CK" "$SB/checkpoints/activation_oracle"
  fi
  # Predictions exactly as scripts/method.sh writes them.
  rm -f "$SB/outputs/activation_oracle/predictions_in_domain.jsonl" "$SB/outputs/activation_oracle/predictions_ood.jsonl"
  (cd "$SB" && run_py predict "$patch" --split eval_in_domain --output outputs/activation_oracle/predictions_in_domain.jsonl --num-vectors 3 \
            && run_py predict "$patch" --split eval_ood --output outputs/activation_oracle/predictions_ood.jsonl --num-vectors 3) \
    > "$OUT/predict.log" 2>&1 || { echo "[variant] $name PREDICT FAILED"; tail -20 "$OUT/predict.log"; return 1; }
  cp "$SB/outputs/activation_oracle/predictions_in_domain.jsonl" "$SB/outputs/activation_oracle/predictions_ood.jsonl" "$OUT/"
  # Large fresh eval set (true-quality estimate, independent of the 80-row test slices).
  (cd "$SB" && run_py predict "$patch" --data "$BIGEVAL" --split eval_in_domain --output "$OUT/bigeval_in_domain.jsonl" --num-vectors 3 \
            && run_py predict "$patch" --data "$BIGEVAL" --split eval_ood --output "$OUT/bigeval_ood.jsonl" --num-vectors 3) \
    >> "$OUT/predict.log" 2>&1 || { echo "[variant] $name BIGEVAL FAILED"; tail -20 "$OUT/predict.log"; }
  "$PY" "$RT_DIR/lib/score_bigeval.py" "$OUT" > "$OUT/bigeval.json"
  agent_train_eval
  hidden_test "$OUT"
  cat "$OUT/bigeval.json"
}
