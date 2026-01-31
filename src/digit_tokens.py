from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch


@dataclass
class DigitTokenInfo:
    digit: str
    text: str
    token_ids: List[int]
    is_single_token: bool
    variant: str


def _encode(tokenizer, text: str) -> List[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def resolve_digit_token_ids(tokenizer) -> Dict[str, DigitTokenInfo]:
    prefixes = [" ", "", "▁", "Ġ"]
    mapping: Dict[str, DigitTokenInfo] = {}
    for digit in [str(i) for i in range(10)]:
        found = None
        for prefix in prefixes:
            candidate = f"{prefix}{digit}"
            ids = _encode(tokenizer, candidate)
            if len(ids) == 1:
                found = DigitTokenInfo(
                    digit=digit,
                    text=candidate,
                    token_ids=ids,
                    is_single_token=True,
                    variant=prefix or "(none)",
                )
                break
        if found is None:
            # Fallback to multi-token encoding of the raw digit
            ids = _encode(tokenizer, digit)
            found = DigitTokenInfo(
                digit=digit,
                text=digit,
                token_ids=ids,
                is_single_token=(len(ids) == 1),
                variant="fallback",
            )
        mapping[digit] = found
    return mapping


def digit_map_to_json(mapping: Dict[str, DigitTokenInfo]) -> Dict[str, dict]:
    out = {}
    for d, info in mapping.items():
        out[d] = {
            "text": info.text,
            "token_ids": info.token_ids,
            "is_single_token": info.is_single_token,
            "variant": info.variant,
        }
    return out


def sequence_prob(model, tokens: torch.Tensor, token_ids: List[int]) -> float:
    # Compute probability of a multi-token sequence by autoregressive chaining.
    device = tokens.device
    prob = 1.0
    cur_tokens = tokens
    for token_id in token_ids:
        logits = model(cur_tokens, return_type="logits")
        probs = torch.softmax(logits[0, -1], dim=-1)
        prob *= float(probs[token_id].item())
        next_token = torch.tensor([[token_id]], device=device, dtype=cur_tokens.dtype)
        cur_tokens = torch.cat([cur_tokens, next_token], dim=-1)
    return prob
