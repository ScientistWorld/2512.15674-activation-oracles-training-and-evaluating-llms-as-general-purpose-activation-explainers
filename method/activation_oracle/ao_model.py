"""Activation Oracle utilities implementing the paper's injection mechanism."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass
class InjectionSpec:
    vectors: torch.Tensor
    positions: torch.Tensor
    coefficient: float = 1.0


def layer_percent_to_index(num_layers: int, percent: int) -> int:
    return max(0, min(num_layers - 1, round((percent / 100.0) * (num_layers - 1))))


def model_layers(model):
    """Return the transformer block list for HF causal LMs and PEFT wrappers."""
    candidates = [
        model,
        getattr(model, "model", None),
        getattr(getattr(model, "model", None), "model", None),
        getattr(model, "base_model", None),
        getattr(getattr(model, "base_model", None), "model", None),
        getattr(getattr(getattr(model, "base_model", None), "model", None), "model", None),
    ]
    for candidate in candidates:
        if candidate is not None and hasattr(candidate, "layers"):
            return candidate.layers
    raise AttributeError(f"Could not locate transformer layers on {type(model).__name__}")


def collect_residual_activations(model, input_ids, attention_mask, layer_index: int) -> torch.Tensor:
    """Collect residual stream output after a transformer layer."""
    captured = {}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["hidden"] = hidden.detach()

    handle = model_layers(model)[layer_index].register_forward_hook(hook)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    handle.remove()
    if was_training:
        model.train()
    return captured["hidden"]


@contextmanager
def additive_norm_matched_injection(model, spec: InjectionSpec, injection_layer: int = 1):
    """Add h_norm * v / ||v|| at placeholder positions after layer 1.

    This is Eq. 1 from the paper. `positions` is shaped [B, K], and
    `vectors` is shaped [B, K, D].
    """

    vectors = spec.vectors
    positions = spec.positions
    coefficient = spec.coefficient

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        edited = hidden.clone()
        batch = torch.arange(edited.shape[0], device=edited.device)[:, None]
        pos = positions.to(edited.device)
        vec = vectors.to(edited.device, dtype=edited.dtype)
        base = edited[batch, pos, :]
        base_norm = base.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        vec_norm = vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        edited[batch, pos, :] = base + coefficient * base_norm * (vec / vec_norm)
        if isinstance(output, tuple):
            return (edited, *output[1:])
        return edited

    handle = model_layers(model)[injection_layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
