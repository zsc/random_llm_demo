#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.digit_tokens import resolve_digit_token_ids
from src.io_utils import prompt_slug, save_csv, update_outputs_readme
from src.metrics import MetricName
from src.model_loader import load_model, resolve_dtype, select_device, set_seed
from src.patching import activation_patching
from src.plotting import plot_heatmap

DEFAULT_CLEAN = "I'm thinking of a random number between 0 and 9. The number is 7"
DEFAULT_CORR = "I'm thinking of a random number between 0 and 9. The number is 1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Activation patching")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--clean_prompt", default=DEFAULT_CLEAN)
    parser.add_argument("--corrupted_prompt", default=DEFAULT_CORR)
    parser.add_argument("--target_clean_digit", default="7")
    parser.add_argument("--target_corrupted_digit", default="1")
    parser.add_argument("--metric", choices=["logit_diff", "prob_diff"], default="logit_diff")
    parser.add_argument("--hook", default="resid_pre")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--outdir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hooks = [h.strip() for h in args.hook.split(",") if h.strip()]

    set_seed(args.seed)
    device = select_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    model = load_model(args.model, device=device, dtype=dtype)

    digit_map = resolve_digit_token_ids(model.tokenizer)
    clean_digit = str(args.target_clean_digit)
    corr_digit = str(args.target_corrupted_digit)

    if not digit_map[clean_digit].is_single_token or not digit_map[corr_digit].is_single_token:
        raise ValueError("Target digits must resolve to single tokens for patching.")

    target_clean_id = digit_map[clean_digit].token_ids[0]
    target_corr_id = digit_map[corr_digit].token_ids[0]

    impact = activation_patching(
        model,
        args.clean_prompt,
        args.corrupted_prompt,
        hooks,
        target_clean_id,
        target_corr_id,
        metric=args.metric,
    )

    pair_slug = prompt_slug(f"clean-{clean_digit}-{args.clean_prompt}-corr-{corr_digit}-{args.corrupted_prompt}")
    out_png = Path(args.outdir) / "patching" / args.model / f"{pair_slug}_activation_heatmap.png"
    out_csv = Path(args.outdir) / "patching" / args.model / f"{pair_slug}_activation_top.csv"

    # Save top-N patch points
    flat = []
    for layer in range(impact.shape[0]):
        for h_idx, hook in enumerate(hooks):
            flat.append({
                "layer": layer,
                "hook": hook,
                "impact": float(impact[layer, h_idx]),
            })
    flat_sorted = sorted(flat, key=lambda x: abs(x["impact"]), reverse=True)[:20]
    save_csv(out_csv, flat_sorted, fieldnames=["layer", "hook", "impact"])

    plot_heatmap(
        impact,
        hooks,
        [str(i) for i in range(model.cfg.n_layers)],
        f"Activation Patching ({args.metric})",
        out_png,
    )

    update_outputs_readme(
        args.outdir,
        {
            "model": args.model,
            "n_layers": model.cfg.n_layers,
            "n_heads": model.cfg.n_heads,
            "notes": ["activation patching completed"],
        },
    )

    print("Top patch points:")
    for item in flat_sorted:
        print(f"Layer {item['layer']:02d} | {item['hook']} | Impact {item['impact']:.6f}")

    print(f"Saved: {out_png}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
