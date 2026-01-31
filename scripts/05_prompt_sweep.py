#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.digit_tokens import resolve_digit_token_ids, sequence_prob
from src.io_utils import load_prompts_yaml, save_csv, update_outputs_readme
from src.model_loader import load_model, resolve_dtype, select_device, set_seed
from src.plotting import plot_bar


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prompt sweep for digit bias")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--config", default="configs/prompts.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--outdir", default="outputs")
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    set_seed(args.seed)
    device = select_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    model = load_model(args.model, device=device, dtype=dtype)

    prompts = load_prompts_yaml(args.config)
    digit_map = resolve_digit_token_ids(model.tokenizer)

    rows = []
    for item in prompts:
        pid = item.get("id", "")
        text = item.get("text", "")
        tokens = model.to_tokens(text)
        with torch.inference_mode():
            logits = model(tokens, return_type="logits")
        last_logits = logits[0, -1]
        probs = torch.softmax(last_logits, dim=-1)

        digit_probs = {}
        for d, info in digit_map.items():
            if info.is_single_token:
                digit_probs[d] = float(probs[info.token_ids[0]].item())
            else:
                digit_probs[d] = sequence_prob(model, tokens, info.token_ids)

        top_digit = max(digit_probs.items(), key=lambda x: x[1])[0]
        top_prob = digit_probs[top_digit]

        row = {
            "id": pid,
            "prompt": text,
            "top_digit": top_digit,
            "top_prob": round(top_prob, 6),
        }
        for d in range(10):
            row[f"p{d}"] = round(digit_probs[str(d)], 6)
        rows.append(row)

        if args.plot:
            out_png = Path(args.outdir) / "prompt_sweep" / args.model / f"{pid}_topprob.png"
            plot_bar([digit_probs[str(d)] for d in range(10)], [str(d) for d in range(10)], f"{pid} top probs", out_png)

    out_csv = Path(args.outdir) / "prompt_sweep" / args.model / "sweep.csv"
    save_csv(out_csv, rows)

    update_outputs_readme(
        args.outdir,
        {
            "model": args.model,
            "prompt_ids": [item.get("id", "") for item in prompts],
            "notes": ["prompt sweep completed"],
        },
    )

    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
