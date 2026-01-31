from __future__ import annotations

from typing import Literal

import torch


MetricName = Literal["logit_diff", "prob_diff"]


def logit_diff(logits: torch.Tensor, target_clean: int, target_corrupted: int, position: int = -1) -> float:
    return float(logits[0, position, target_clean] - logits[0, position, target_corrupted])


def prob_diff(logits: torch.Tensor, target_clean: int, target_corrupted: int, position: int = -1) -> float:
    probs = torch.softmax(logits[0, position], dim=-1)
    return float(probs[target_clean] - probs[target_corrupted])


def compute_metric(logits: torch.Tensor, target_clean: int, target_corrupted: int, metric: MetricName, position: int = -1) -> float:
    if metric == "logit_diff":
        return logit_diff(logits, target_clean, target_corrupted, position=position)
    if metric == "prob_diff":
        return prob_diff(logits, target_clean, target_corrupted, position=position)
    raise ValueError(f"Unknown metric: {metric}")
