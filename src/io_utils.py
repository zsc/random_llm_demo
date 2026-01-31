import csv
import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml


RE_SLUG = re.compile(r"[^a-z0-9]+")


def slugify(text: str, max_len: int = 60) -> str:
    text = text.lower().strip()
    text = RE_SLUG.sub("-", text).strip("-")
    if not text:
        text = "prompt"
    if len(text) > max_len:
        text = text[:max_len].rstrip("-")
    return text


def prompt_slug(prompt: str, max_len: int = 60) -> str:
    base = slugify(prompt, max_len=max_len)
    h = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:8]
    return f"{base}-{h}"


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: str | Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=True)


def save_csv(path: str | Path, rows: Iterable[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    rows = list(rows)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_prompts_yaml(path: str | Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    prompts = data.get("prompts", [])
    return prompts


def get_prompt_by_id(path: str | Path, prompt_id: str) -> str:
    prompts = load_prompts_yaml(path)
    for item in prompts:
        if item.get("id") == prompt_id:
            return item.get("text", "")
    raise ValueError(f"prompt_id '{prompt_id}' not found in {path}")


def _git_commit(repo_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def update_outputs_readme(outdir: str | Path, info: Dict[str, Any]) -> None:
    outdir = Path(outdir)
    ensure_dir(outdir)
    info_path = outdir / "run_info.json"
    existing: Dict[str, Any] = {}
    if info_path.exists():
        try:
            existing = json.loads(info_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    # Merge fields
    merged = dict(existing)
    for key, value in info.items():
        if value is None:
            continue
        if isinstance(value, list):
            prev = merged.get(key, [])
            if isinstance(prev, list):
                merged[key] = sorted(set(prev + value))
            else:
                merged[key] = value
        else:
            merged[key] = value

    merged["last_updated"] = _now_iso()

    save_json(info_path, merged)

    repo_root = Path(__file__).resolve().parents[1]
    commit = _git_commit(repo_root)

    lines = [
        "# Outputs Summary",
        "",
        f"- Timestamp: {merged.get('last_updated', _now_iso())}",
        f"- Commit: {commit}",
        f"- Model: {merged.get('model', 'unknown')}",
        f"- Layers: {merged.get('n_layers', 'unknown')}",
        f"- Heads: {merged.get('n_heads', 'unknown')}",
        f"- Prompts: {', '.join(merged.get('prompt_ids', [])) if merged.get('prompt_ids') else 'unknown'}",
        "- Base prompt top digit: "
        f"{merged.get('base_top_digit', 'unknown')} "
        f"(p={merged.get('base_top_prob', 'unknown')})",
        "- Logit lens bias onset layer: "
        f"{merged.get('logit_lens_onset_layer', 'unknown')} (K={merged.get('logit_lens_k', 'unknown')})",
    ]

    notes = merged.get("notes")
    if notes:
        if isinstance(notes, list):
            lines.append(f"- Notes: {'; '.join(notes)}")
        else:
            lines.append(f"- Notes: {notes}")

    (outdir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
