#!/bin/bash
# HARDENING JOB 2 (2 GPUs): finishes the hardening runs (3x-data variants, extra reference
# seeds, 1/3-data variant, the end-to-end scripts/reproduce.sh), then shortcut attempts
# and scoring through scripts/evaluate_{train,test}.sh. Runs finished in job 1 are skipped.
set -euo pipefail
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"
export PYTHONUNBUFFERED=1
echo "nproc $(nproc)"
python3 -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'gpus', torch.cuda.device_count())"
bash redteam/hardening/run_all.sh
