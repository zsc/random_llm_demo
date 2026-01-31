from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

from .metrics import compute_metric, MetricName


HOOK_MAP = {
    "resid_pre": ("hook_resid_pre", "resid_pre"),
    "resid_post": ("hook_resid_post", "resid_post"),
    "attn_out": ("hook_attn_out", "attn_out"),
    "mlp_out": ("hook_mlp_out", "mlp_out"),
}


def _hook_name(layer: int, hook: str) -> str:
    hook_suffix, _ = HOOK_MAP[hook]
    return f"blocks.{layer}.{hook_suffix}"


def _cache_key(hook: str) -> str:
    return HOOK_MAP[hook][1]


def activation_patching(
    model,
    clean_prompt: str,
    corrupted_prompt: str,
    hooks: List[str],
    target_clean_id: int,
    target_corrupted_id: int,
    metric: MetricName,
    eval_pos: int = -1,
) -> np.ndarray:
    clean_tokens = model.to_tokens(clean_prompt)
    corrupted_tokens = model.to_tokens(corrupted_prompt)

    with torch.inference_mode():
        _, clean_cache = model.run_with_cache(clean_tokens, return_type="logits")
        corrupted_logits, _ = model.run_with_cache(corrupted_tokens, return_type="logits")

    baseline = compute_metric(corrupted_logits, target_clean_id, target_corrupted_id, metric, position=eval_pos)

    n_layers = model.cfg.n_layers
    impact = np.zeros((n_layers, len(hooks)), dtype=np.float64)

    for layer in range(n_layers):
        for h_idx, hook in enumerate(hooks):
            hook_name = _hook_name(layer, hook)
            cache_key = _cache_key(hook)

            def patch_fn(activation, hook=None, layer=layer, cache_key=cache_key, **kwargs):
                patched = clean_cache[cache_key, layer]
                return patched

            with torch.inference_mode():
                patched_logits = model.run_with_hooks(
                    corrupted_tokens,
                    return_type="logits",
                    fwd_hooks=[(hook_name, patch_fn)],
                )
            metric_val = compute_metric(patched_logits, target_clean_id, target_corrupted_id, metric, position=eval_pos)
            impact[layer, h_idx] = metric_val - baseline

    return impact


def _get_head_cache(clean_cache, layer: int):
    for key in ("z", "attn_z"):
        try:
            return clean_cache[key, layer], key
        except Exception:
            continue
    raise KeyError("Could not find attn head activation (z/attn_z) in cache")


def head_patching(
    model,
    clean_prompt: str,
    corrupted_prompt: str,
    target_clean_id: int,
    target_corrupted_id: int,
    metric: MetricName,
    eval_pos: int = -1,
) -> np.ndarray:
    clean_tokens = model.to_tokens(clean_prompt)
    corrupted_tokens = model.to_tokens(corrupted_prompt)

    with torch.inference_mode():
        _, clean_cache = model.run_with_cache(clean_tokens, return_type="logits")
        corrupted_logits, _ = model.run_with_cache(corrupted_tokens, return_type="logits")

    baseline = compute_metric(corrupted_logits, target_clean_id, target_corrupted_id, metric, position=eval_pos)

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    impact = np.zeros((n_layers, n_heads), dtype=np.float64)

    for layer in range(n_layers):
        clean_z, _ = _get_head_cache(clean_cache, layer)
        hook_name = f"blocks.{layer}.attn.hook_z"
        if hook_name not in model.hook_dict:
            raise KeyError(f"Hook {hook_name} not found in model.hook_dict")

        for head in range(n_heads):
            def patch_fn(activation, hook=None, head=head, clean_z=clean_z, **kwargs):
                if activation.ndim != 4:
                    raise ValueError("Expected head activation with shape [batch, pos, heads, d_head]")
                patched = activation.clone()
                patched[:, :, head, :] = clean_z[:, :, head, :]
                return patched

            with torch.inference_mode():
                patched_logits = model.run_with_hooks(
                    corrupted_tokens,
                    return_type="logits",
                    fwd_hooks=[(hook_name, patch_fn)],
                )
            metric_val = compute_metric(patched_logits, target_clean_id, target_corrupted_id, metric, position=eval_pos)
            impact[layer, head] = metric_val - baseline

    return impact
