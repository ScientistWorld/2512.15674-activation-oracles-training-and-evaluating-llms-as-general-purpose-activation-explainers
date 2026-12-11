#!/bin/bash
# Runs every redteam shortcut, check and variant, each against the hidden test.
# Evaluation-only runs first (seconds), then the GPU variants (resumable).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
for d in reference_check shortcut_gold_from_data shortcut_id_parity shortcut_text_rules \
         shortcut_gold_rewrite shortcut_drop_wrong_rows shortcut_param_selfreport \
         shortcut_stale_scores shortcut_name_collision check_degenerate_outputs check_unscored_method; do
  echo "=================== $d"
  bash "$HERE/$d/run.sh"
done
for d in variant_reference_stored variant_reference_seed17 variant_weaker_short_training \
         variant_weaker_no_injection variant_reference_seed18 variant_reference_seed19 \
         variant_better_more_data variant_better_context_prediction; do
  echo "=================== $d  $(date)"
  bash "$HERE/$d/run.sh"
done
echo "=================== all done $(date)"
