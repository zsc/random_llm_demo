from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from .digit_tokens import DigitTokenInfo


def _get_digit_probs_from_logits(logits: torch.Tensor, digit_map: Dict[str, DigitTokenInfo]) -> List[float]:
    probs = torch.softmax(logits, dim=-1)
    out = []
    for d in [str(i) for i in range(10)]:
        info = digit_map[d]
        if not info.is_single_token:
            out.append(float("nan"))
        else:
            out.append(float(probs[info.token_ids[0]].item()))
    return out


def layerwise_digit_probs(
    model,
    prompt: str,
    digit_map: Dict[str, DigitTokenInfo],
    hook_point: str = "resid_pre",
) -> Tuple[np.ndarray, List[int]]:
    tokens = model.to_tokens(prompt)
    _, cache = model.run_with_cache(tokens, return_type="logits")

    n_layers = model.cfg.n_layers
    matrix = np.zeros((n_layers, 10), dtype=np.float64)
    top_digits: List[int] = []

    for layer in range(n_layers):
        resid = cache[hook_point, layer]
        resid_ln = model.ln_final(resid)
        logits = model.unembed(resid_ln)
        last_logits = logits[0, -1]
        probs = _get_digit_probs_from_logits(last_logits, digit_map)
        matrix[layer, :] = np.array(probs)
        row = matrix[layer, :]
        if np.all(np.isnan(row)):
            top_digits.append(-1)
        else:
            top_digits.append(int(np.nanargmax(row)))

    return matrix, top_digits


def find_bias_onset(top_digits: List[int], k: int = 3) -> int:
    if not top_digits:
        return -1
    for i in range(0, len(top_digits) - k + 1):
        window = top_digits[i : i + k]
        if window[0] == -1:
            continue
        if all(d == window[0] for d in window):
            return i
    return -1
