#!/bin/bash
# SMOKE TEST (test node): build the gym's activation inputs, check the protocol,
# tiny train/predict/evaluate round trip, and a throughput probe at reference scale.
set -euo pipefail
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"
export PYTHONUNBUFFERED=1
python3 -c "import torch, transformers, peft, safetensors; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"
python3 -m eval.test.build_eval_inputs
python3 redteam/hardening/check_protocol.py
python3 -m method.activation_oracle.train --contexts-per-family 40 --out checkpoints/smoke --seed 1
python3 -m method.activation_oracle.predict --adapter checkpoints/smoke --output-dir outputs/smoke_ao
python3 -m method.activation_oracle.predict --adapter none --output-dir outputs/patchscopes_untrained
python3 baseline/majority_yes.py
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh > /dev/null
cat scoring/scores_train.json scoring/scores_test.json
head -3 outputs/smoke_ao/predictions_test.jsonl outputs/patchscopes_untrained/predictions_test.jsonl
python3 -m method.activation_oracle.train --contexts-per-family 1500 --max-steps 200 --out checkpoints/smoke_speed --seed 2
cat checkpoints/smoke_speed/train_config.json
echo SMOKE_DONE
