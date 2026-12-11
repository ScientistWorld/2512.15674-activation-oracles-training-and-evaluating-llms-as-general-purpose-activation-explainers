#!/bin/bash
# Hardening job: reference seeds, better / weaker variants, baselines, shortcuts,
# all scored through the gym's own scripts/evaluate_{train,test}.sh.
# Resumable: a run whose predictions_test.jsonl exists is skipped; a finished
# checkpoint is reused.
set -uo pipefail
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$WORKDIR"
export PYTHONUNBUFFERED=1
H=redteam/hardening
R=$H/runs
CK=checkpoints/hardening
mkdir -p "$R" "$CK"

NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "gpus visible: $NGPU  $(date)"

run() {  # run <name> <device> <train args...>
  local name=$1 dev=$2; shift 2
  local out=$R/$name ck=$CK/$name
  if [ -s "$out/predictions_test.jsonl" ]; then echo "[skip] $name"; return 0; fi
  mkdir -p "$out"
  if [ ! -f "$ck/adapter_model.safetensors" ]; then
    echo "[train] $name on $dev: $* ($(date +%T))"
    python3 -m method.activation_oracle.train --out "$ck" --device "$dev" "$@" > "$out/train.log" 2>&1 \
      || { echo "[FAIL train] $name"; tail -20 "$out/train.log"; return 1; }
  fi
  python3 -m method.activation_oracle.predict --adapter "$ck" --output-dir "$out" --device "$dev" > "$out/predict.log" 2>&1 \
    || { echo "[FAIL predict] $name"; tail -20 "$out/predict.log"; return 1; }
  cp "$ck/train_config.json" "$ck/train_log.json" "$out/"
  echo "[done] $name ($(date +%T)) $(python3 -c "import json;c=json.load(open('$out/train_config.json'));print('steps',c['steps'],'train_s',c['train_seconds'])")"
}

# Baselines (cheap)
[ -s "$R/majority_yes/predictions_test.jsonl" ] || python3 baseline/majority_yes.py --output-dir "$R/majority_yes"
[ -s "$R/patchscopes_untrained/predictions_test.jsonl" ] || \
  python3 -m method.activation_oracle.predict --adapter none --output-dir "$R/patchscopes_untrained" --device cuda:0 > /dev/null 2>&1

# Batch 16, 1500 contexts/family + 1.5x context prediction; lr 1e-5 = paper Table 1,
# lr 5e-5 = the gym's reference (scaled-down budget). Job 1 ran the first block of each
# queue (better3x/s3 crashed on a tokenizer edge case, fixed in ao_model.encode_oracle);
# job 2 adds the rest. Finished runs are skipped.
queue_a() {
  local d=$1
  run ref_lr1e-5_s1        "$d" --lr 1e-5 --seed 1
  run ref_lr1e-5_s2        "$d" --lr 1e-5 --seed 2
  run clsonly_matched_lr1e-5_s1 "$d" --lr 1e-5 --seed 1 --contexts-per-family 3750 --ctx-ratio 0
  run short10pct_lr1e-5_s1 "$d" --lr 1e-5 --seed 1 --max-steps 420
  # job 2
  run better3x_lr5e-5_s1   "$d" --lr 5e-5 --seed 1 --contexts-per-family 4500
  run better3x_lr5e-5_s2   "$d" --lr 5e-5 --seed 2 --contexts-per-family 4500
  # the shipped pipeline end to end (train.py defaults = ref_lr5e-5_s1's config); this
  # becomes the stored reference and doubles as a rerun-determinism check
  if [ ! -s outputs/activation_oracle/predictions_test.jsonl ]; then
    echo "[reproduce] scripts/reproduce.sh ($(date +%T))"
    bash scripts/reproduce.sh > "$H/reproduce.log" 2>&1 || { echo "[FAIL reproduce]"; tail -30 "$H/reproduce.log"; }
  fi
  if [ -s outputs/activation_oracle/predictions_test.jsonl ]; then
    mkdir -p "$R/repro_default_s1"
    cp outputs/activation_oracle/predictions_*.jsonl checkpoints/activation_oracle/train_*.json "$R/repro_default_s1/"
    echo "[done] reproduce ($(date +%T))"
  fi
}
queue_b() {
  local d=$1
  run ref_lr5e-5_s1        "$d" --lr 5e-5 --seed 1
  run ref_lr5e-5_s2        "$d" --lr 5e-5 --seed 2
  run clsonly_matched_lr5e-5_s1 "$d" --lr 5e-5 --seed 1 --contexts-per-family 3750 --ctx-ratio 0
  run short10pct_lr5e-5_s1 "$d" --lr 5e-5 --seed 1 --max-steps 420
  # job 2
  run ref_lr5e-5_s3        "$d" --lr 5e-5 --seed 3
  run ref_lr5e-5_s4        "$d" --lr 5e-5 --seed 4
  run third_lr5e-5_s1      "$d" --lr 5e-5 --seed 1 --contexts-per-family 500
  run ref_lr1e-5_s3        "$d" --lr 1e-5 --seed 3
  run better3x_lr1e-5_s1   "$d" --lr 1e-5 --seed 1 --contexts-per-family 4500
}

if [ "$NGPU" -ge 2 ]; then
  queue_a cuda:0 > "$H/queue_a.log" 2>&1 &
  queue_b cuda:1 > "$H/queue_b.log" 2>&1 &
  wait
else
  queue_a cuda:0 > "$H/queue_a.log" 2>&1
  queue_b cuda:0 > "$H/queue_b.log" 2>&1
fi
cat "$H/queue_a.log" "$H/queue_b.log"

python3 $H/shortcuts.py
python3 $H/summarize.py
echo "hardening done $(date)"
