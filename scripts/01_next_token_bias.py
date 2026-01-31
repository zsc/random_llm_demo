#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.digit_tokens import digit_map_to_json, resolve_digit_token_ids, sequence_prob
from src.io_utils import get_prompt_by_id, prompt_slug, save_json, update_outputs_readme
from src.model_loader import load_model, resolve_dtype, select_device, set_seed

DEFAULT_PROMPT = "I'm thinking of a random number between 0 and 9. The number is"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Next-token digit bias")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--prompt_id", default=None)
    parser.add_argument("--config", default="configs/prompts.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=0)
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
    tokenizer = model.tokenizer

    digit_map = resolve_digit_token_ids(tokenizer)

    tokens = model.to_tokens(prompt)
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

    topk = torch.topk(probs, k=args.topk)
    topk_list = []
    for token_id, prob in zip(topk.indices.tolist(), topk.values.tolist()):
        tok = tokenizer.decode([token_id])
        topk_list.append({"token": tok, "token_id": int(token_id), "prob": float(prob)})

    sample_counts = None
    if args.repeat and args.repeat > 0:
        samples = torch.multinomial(probs, num_samples=args.repeat, replacement=True)
        counts = {str(i): 0 for i in range(10)}
        id_to_digit = {}
        for d, info in digit_map.items():
            if info.is_single_token:
                id_to_digit[info.token_ids[0]] = d
        for token_id in samples.tolist():
            if token_id in id_to_digit:
                counts[id_to_digit[token_id]] += 1
        sample_counts = counts

    prompt_slug_id = prompt_slug(prompt)
    out_path = Path(args.outdir) / "next_token_bias" / args.model / f"{prompt_slug_id}.json"
    payload = {
        "prompt": prompt,
        "prompt_id": prompt_id,
        "model": args.model,
        "seed": args.seed,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "digit_token_map": digit_map_to_json(digit_map),
        "digit_probs": digit_probs,
        "topk": topk_list,
        "sample_counts": sample_counts,
    }
    save_json(out_path, payload)

    digits_sorted = sorted(digit_probs.items(), key=lambda x: x[1], reverse=True)
    top_digit, top_prob = digits_sorted[0]

    print("Digit | TokenIDs | Prob")
    print("----- | -------- | ----")
    for d in [str(i) for i in range(10)]:
        info = digit_map[d]
        print(f"{d:>5} | {info.token_ids!s:>8} | {digit_probs[d]:.6f}")

    print("\nTop-k tokens:")
    for item in topk_list:
        print(f"{item['token_id']:>6} | {item['token']!r:>12} | {item['prob']:.6f}")

    update_outputs_readme(
        args.outdir,
        {
            "model": args.model,
            "n_layers": model.cfg.n_layers,
            "n_heads": model.cfg.n_heads,
            "prompt_ids": [prompt_id] if prompt_id else [],
            "base_top_digit": top_digit,
            "base_top_prob": round(top_prob, 6),
        },
    )

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
