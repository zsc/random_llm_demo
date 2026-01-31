#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.digit_tokens import resolve_digit_token_ids
from src.io_utils import get_prompt_by_id, prompt_slug, update_outputs_readme
from src.logit_lens import find_bias_onset, layerwise_digit_probs
from src.model_loader import load_model, resolve_dtype, select_device, set_seed
from src.plotting import plot_heatmap

DEFAULT_PROMPT = "I'm thinking of a random number between 0 and 9. The number is"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Layer-wise logit lens for digits")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--prompt_id", default=None)
    parser.add_argument("--config", default="configs/prompts.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--hook", default="resid_pre")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--log_scale", action="store_true")
    parser.add_argument("--outdir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt = args.prompt
    prompt_id = args.prompt_id
    if prompt is None and prompt_id:
        prompt = get_prompt_by_id(args.config, prompt_id)
    if prompt is None:
        prompt = DEFAULT_PROMPT
        prompt_id = prompt_id or "base"

    set_seed(args.seed)
    device = select_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    model = load_model(args.model, device=device, dtype=dtype)

    digit_map = resolve_digit_token_ids(model.tokenizer)

    matrix, top_digits = layerwise_digit_probs(model, prompt, digit_map, hook_point=args.hook)
    onset_layer = find_bias_onset(top_digits, k=args.k)

    for layer, top_digit in enumerate(top_digits):
        print(f"Layer {layer:02d} | top digit = {top_digit}")
    if onset_layer >= 0:
        print(f"Bias onset layer (K={args.k}): {onset_layer}")
    else:
        print(f"Bias onset layer (K={args.k}): not found")

    df = pd.DataFrame(matrix, columns=[f"d{i}" for i in range(10)])
    df.insert(0, "layer", list(range(model.cfg.n_layers)))

    slug = prompt_slug(prompt)
    out_csv = Path(args.outdir) / "logit_lens" / args.model / f"{slug}_digits.csv"
    out_png = Path(args.outdir) / "logit_lens" / args.model / f"{slug}_heatmap.png"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    plot_heatmap(
        matrix,
        [str(i) for i in range(10)],
        [str(i) for i in range(model.cfg.n_layers)],
        f"Logit Lens ({args.hook})",
        out_png,
        log_scale=args.log_scale,
    )

    update_outputs_readme(
        args.outdir,
        {
            "model": args.model,
            "n_layers": model.cfg.n_layers,
            "n_heads": model.cfg.n_heads,
            "prompt_ids": [prompt_id] if prompt_id else [],
            "logit_lens_onset_layer": onset_layer if onset_layer >= 0 else "not_found",
            "logit_lens_k": args.k,
        },
    )

    print(f"Saved: {out_csv}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
