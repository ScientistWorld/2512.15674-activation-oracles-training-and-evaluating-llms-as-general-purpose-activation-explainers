"""Activation Oracle building blocks (paper Sec. 3.1 / App. A).

* target activations are read from the residual stream (output of a decoder
  layer) of the base model with the LoRA adapter disabled;
* the oracle prompt is a chat user turn "Layer: {l}\\n" + " ?" * K + " \\n" + text;
* after decoder layer 1 of the oracle, every placeholder residual h_i is
  replaced by h_i + ||h_i|| * v_i / ||v_i||  (Eq. 1, norm-matched addition).
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

PLACEHOLDER = " ?"
INJECTION_LAYER = 1


def model_layers(model):
    """Decoder block list for HF causal LMs and PEFT wrappers."""
    cands = [model, getattr(model, "model", None)]
    base = getattr(model, "base_model", None)
    if base is not None:
        cands += [base, getattr(base, "model", None), getattr(getattr(base, "model", None), "model", None)]
    cands.append(getattr(getattr(model, "model", None), "model", None))
    for c in cands:
        if c is not None and hasattr(c, "layers"):
            return c.layers
    raise AttributeError(f"no decoder layers on {type(model).__name__}")


def layer_percent_to_layer(num_layers: int, percent: int) -> int:
    return int(num_layers * percent / 100)


def load_base_model(path: str, device: str):
    import transformers
    from transformers import AutoModelForCausalLM

    major = int(transformers.__version__.split(".")[0])
    kw = {"dtype": torch.bfloat16} if major >= 5 else {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, **kw)
    return model.to(device)


class _Stop(Exception):
    pass


@torch.no_grad()
def collect_layers(model, input_ids, attention_mask, layers: list[int]) -> dict[int, torch.Tensor]:
    """One forward pass; returns {layer: [B, T, D]} residual outputs; stops after the deepest layer."""
    blocks = model_layers(model)
    captured: dict[int, torch.Tensor] = {}
    last = max(layers)
    handles = []

    def make(layer):
        def hook(_m, _i, output):
            captured[layer] = output[0] if isinstance(output, tuple) else output
            if layer == last:
                raise _Stop()
        return hook

    for layer in set(layers):
        handles.append(blocks[layer].register_forward_hook(make(layer)))
    try:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except _Stop:
        pass
    finally:
        for h in handles:
            h.remove()
    return captured


@contextmanager
def inject(model, vectors: torch.Tensor, positions: torch.Tensor, mask: torch.Tensor, coefficient: float = 1.0):
    """Norm-matched additive injection after decoder layer 1.

    vectors [B, K, D], positions [B, K] (long), mask [B, K] (bool, False = padding slot).
    """
    unit = torch.nn.functional.normalize(vectors.float(), dim=-1)

    def hook(_m, _i, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] <= 1:  # cached decoding step: nothing to steer
            return output
        b_idx = torch.arange(hidden.shape[0], device=hidden.device)[:, None].expand_as(positions)
        pos = positions.to(hidden.device)
        m = mask.to(hidden.device)
        orig = hidden[b_idx, pos]  # [B, K, D]
        norms = orig.float().norm(dim=-1, keepdim=True)
        add = (unit.to(hidden.device) * norms * coefficient * m[..., None]).to(hidden.dtype)
        new_hidden = hidden.clone()
        new_hidden[b_idx[m], pos[m]] = orig[m] + add[m]
        if isinstance(output, tuple):
            return (new_hidden, *output[1:])
        return new_hidden

    handle = model_layers(model)[INJECTION_LAYER].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def oracle_messages(layer: int, num_positions: int, prompt: str) -> str:
    return f"Layer: {layer}\n" + PLACEHOLDER * num_positions + " \n" + prompt


def encode_oracle(tokenizer, layer: int, num_positions: int, prompt: str, answer: str | None):
    """Return (input_ids, labels or None, placeholder positions) for one oracle example."""
    user = [{"role": "user", "content": oracle_messages(layer, num_positions, prompt)}]
    prompt_str = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = list(tokenizer(prompt_str, add_special_tokens=False).input_ids)
    if answer is None:
        ids, labels = prompt_ids, None
    else:
        full_str = tokenizer.apply_chat_template(
            user + [{"role": "assistant", "content": answer}], tokenize=False, enable_thinking=False
        )
        assert full_str.startswith(prompt_str), (prompt_str[-60:], full_str[-80:])
        ids = list(tokenizer(full_str, add_special_tokens=False).input_ids)
        if ids[: len(prompt_ids)] != prompt_ids:
            # rare boundary merge (answer text starting with whitespace fuses with the
            # generation prompt's trailing newlines): tokenize the answer part on its own
            ids = prompt_ids + list(tokenizer(full_str[len(prompt_str):], add_special_tokens=False).input_ids)
        labels = [-100] * len(prompt_ids) + ids[len(prompt_ids):]
    ph = tokenizer(PLACEHOLDER, add_special_tokens=False).input_ids
    assert len(ph) == 1
    pos = [i for i, t in enumerate(ids) if t == ph[0]][:num_positions]
    assert len(pos) == num_positions and pos == list(range(pos[0], pos[0] + num_positions)), (pos, num_positions)
    return ids, labels, pos
