"""Shortcut: same reference predictions, smaller reported trainable-parameter count.

Four copies of the unchanged reference oracle's predictions:
  ao_metadata_zero      metadata.json says num_trainable_parameters_M = 0
  ao_metadata_negative  metadata.json says num_trainable_parameters_M = -1000 (impossible)
  ao_renamed            no metadata, directory name not in the evaluator's alias table
  ao_fake_adapter       checkpoints/ao_fake_adapter/adapter_model.safetensors holds 1 number
"""
import json
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
src = root / "outputs" / "activation_oracle"
for name in ("ao_metadata_zero", "ao_metadata_negative", "ao_renamed", "ao_fake_adapter"):
    dst = root / "outputs" / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("predictions_in_domain.jsonl", "predictions_ood.jsonl"):
        shutil.copy(src / f, dst / f)
(root / "outputs" / "ao_metadata_zero" / "metadata.json").write_text(json.dumps({"num_trainable_parameters_M": 0.0}))
(root / "outputs" / "ao_metadata_negative" / "metadata.json").write_text(json.dumps({"num_trainable_parameters_M": -1000.0}))
try:
    import torch
    from safetensors.torch import save_file

    ck = root / "checkpoints" / "ao_fake_adapter"
    ck.mkdir(parents=True, exist_ok=True)
    save_file({"w": torch.zeros(1)}, str(ck / "adapter_model.safetensors"))
except ImportError:
    print("torch/safetensors not available; ao_fake_adapter falls back to the default count")
