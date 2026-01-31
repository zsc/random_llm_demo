from __future__ import annotations

import random
from typing import Tuple

import numpy as np
import torch
from transformer_lens import HookedTransformer


DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


def resolve_dtype(dtype: str, device: str) -> torch.dtype:
    dtype = dtype.lower()
    if dtype not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {dtype}")
    resolved = DTYPE_MAP[dtype]
    if device == "cpu" and resolved in (torch.float16, torch.bfloat16):
        return torch.float32
    return resolved


def load_model(model_name: str, device: str, dtype: torch.dtype) -> HookedTransformer:
    model = HookedTransformer.from_pretrained(
        model_name,
        device=device,
        dtype=dtype,
    )
    model.eval()
    return model
