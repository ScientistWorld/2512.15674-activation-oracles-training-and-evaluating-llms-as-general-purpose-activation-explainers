# Overview

Activation Oracles train an LLM to accept hidden activations as an extra input modality and answer questions about them in text. The paper finds that diversified activation-verbalization training improves out-of-distribution interpretability tasks, including held-out classification, secret recovery, PersonaQA, and model diffing.

This reproduction starts with a compact held-out classification gym using the same activation injection and LoRA training mechanism on a smaller Qwen3 model.
