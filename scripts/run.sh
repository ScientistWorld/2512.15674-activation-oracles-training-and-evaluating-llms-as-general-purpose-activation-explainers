#!/bin/bash
# HARDENING JOB (2 GPUs): reference AO at two learning rates x 3 seeds, a 3x-data
# variant, a classification-only matched-budget variant, a 10%-steps variant,
# baselines, shortcut attempts, and scoring through scripts/evaluate_{train,test}.sh.
set -euo pipefail
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"
export PYTHONUNBUFFERED=1
echo "nproc $(nproc)"
python3 -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'gpus', torch.cuda.device_count())"
bash redteam/hardening/run_all.sh
