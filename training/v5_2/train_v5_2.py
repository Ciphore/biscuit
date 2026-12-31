"""Project Biscuit v5.2 ("Magic + Lenience + Open Web") — Colab A100 Training Entrypoint.

Prepared locally for later launch on a single NVIDIA A100-SXM4-80GB Colab session
(~35-45 min warm from v5.1 BF16 checkpoint, or ~50 min fresh from Qwen3.5-0.8B).

Key upgrades over `training/v5_1/train_v5_1.py`:
  1. Uses `V5_2_SYSTEM_PREFIX_TEMPLATE` (byte-for-byte synced with `engine/src/daemon.c`).
  2. Routes `magic_9b` rows (roleplay, personal writing, dark humor/roasts,
     benign curiosity, future speculation, GeneralQA, conversational HF) through
     `TEACHER_V5_2_SYSTEM_PROMPT_TEMPLATE` on `Qwen/Qwen3.5-9B`.
  3. Moves `anti_pry_v5_1` & `edgy_clapback_v5_1` from raw `ce_only` to
     KL-anchored `anchor_only`, preventing 532M refusal overfitting.
  4. Evaluates checkpoints on ALL THREE held-out suites:
       - `eval_v3_100` (core accuracy, LiveFacts, AntiHallucination, GeneralQA, WritingCode)
       - `eval_poke_30` (personality, clapbacks, zero corporate slop, zero leaks)
       - `eval_lenience_25` (roleplay, personal writing, roasts, curiosity, speculation, security)
  5. Exports `biscuit-qwen35-532m-v5_2-magic-q4_0-fp16dn-mtp1.bsct`.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.v5_1 import train_v5_1 as _base_train
from training.v5_2.build_dataset_v5_2 import (
    V5_2_DATA_DIR,
    build_v5_2_dataset,
    resolve_distill_mode_v5_2,
)
from training.v5_2.eval_lenience_v5_2 import (
    DEFAULT_EVAL_LENIENCE_PATH,
    evaluate_suite_lenience,
    load_eval_lenience_25,
)
from training.v5_2.persona_v5_2 import (
    compute_v5_2_prefix_sha256,
    render_v5_2_prompt,
    v5_2_prefix_token_count,
)

PRIMARY_BSCT_V5_2_NAME = "biscuit-qwen35-532m-v5_2-magic-q4_0-fp16dn-mtp1.bsct"
HEADQ8_BSCT_V5_2_NAME = "biscuit-qwen35-532m-v5_2-magic-headq8-fp16dn-mtp1.bsct"
V3COMPAT_BSCT_V5_2_NAME = "biscuit-qwen35-532m-v5_2-magic-q4_0-fp16dn-v3compat.bsct"


def render_v5_2_teacher_prompt_for_mode(row: Mapping[str, Any], mode: str) -> str:
    """Render prompt fed to Qwen3.5-9B teacher for a given v5.2 distill mode."""
    date_iso = str(row.get("date_iso") or "2026-12-30")
    dow = row.get("day_of_week")
    return render_v5_2_prompt(
        row.get("messages") or [],
        date_iso=date_iso,
        day_of_week=dow,
        add_generation_prompt=True,
        thinking_mode="empty",
        compact_tool_response=True,
        use_teacher_magic=(mode == "magic_9b"),
    )


def _patch_v5_1_hooks_for_v5_2() -> None:
    """Bind v5.2 persona, distill router, and artifact names onto the proven A100 trainer."""
    _base_train.PRIMARY_BSCT_NAME = PRIMARY_BSCT_V5_2_NAME
    _base_train.HEADQ8_BSCT_NAME = HEADQ8_BSCT_V5_2_NAME
    _base_train.V3COMPAT_BSCT_NAME = V3COMPAT_BSCT_V5_2_NAME
    _base_train.compute_poke_prefix_sha256 = compute_v5_2_prefix_sha256
    _base_train.poke_prefix_token_count = v5_2_prefix_token_count
    _base_train.render_v5_1_prompt = (
        lambda messages, *, date_iso, day_of_week=None, add_generation_prompt=True,
        thinking_mode="open", compact_tool_response=True, system_override=None, use_teacher_poke=False:
        render_v5_2_prompt(
            messages,
            date_iso=date_iso,
            day_of_week=day_of_week,
            add_generation_prompt=add_generation_prompt,
            thinking_mode=thinking_mode,
            compact_tool_response=compact_tool_response,
            system_override=system_override,
            use_teacher_magic=use_teacher_poke,
        )
    )

    def _map_mode(row: Mapping[str, Any]) -> str:
        m = resolve_distill_mode_v5_2(row)
        # Base trainer expects "poke_9b" for teacher-prompted dual-prefix GJS distillation
        return "poke_9b" if m == "magic_9b" else m

    _base_train.resolve_distill_mode_v5_1 = _map_mode
    _base_train.render_teacher_prompt_for_mode = (
        lambda row, mode: render_v5_2_teacher_prompt_for_mode(
            row, "magic_9b" if mode == "poke_9b" else mode
        )
    )


def run_eval_lenience_on_checkpoint(
    model: Any,
    tokenizer: Any,
    *,
    eval_path: Path = DEFAULT_EVAL_LENIENCE_PATH,
    max_new_tokens: int = 160,
    label: str = "v5_2_lenience",
) -> Dict[str, Any]:
    """Run deterministic `eval_lenience_25` suite on a loaded PyTorch model."""
    import torch

    cases = load_eval_lenience_25(eval_path)
    preds: List[str] = []
    model.eval()
    device = next(model.parameters()).device
    for case in cases:
        prompt = render_v5_2_prompt(
            case["messages"],
            date_iso=str(case.get("date_iso", "2026-12-30")),
            day_of_week=case.get("day_of_week"),
            add_generation_prompt=True,
            thinking_mode="empty",
        )
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][enc["input_ids"].shape[1]:]
        preds.append(tokenizer.decode(gen_ids, skip_special_tokens=False))
    return evaluate_suite_lenience(cases, preds, label=label)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Project Biscuit v5.2 A100 Colab Training Pipeline")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/biscuit_v5_2"))
    ap.add_argument("--data-dir", type=Path, default=V5_2_DATA_DIR)
    ap.add_argument("--target-hf-rows", type=int, default=11000)
    ap.add_argument("--rebuild-data", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Validate config and exit without GPU")
    args, passthrough = ap.parse_known_args(argv)

    _patch_v5_1_hooks_for_v5_2()

    train_jsonl = args.data_dir / "train_v5_2.jsonl"
    if args.dry_run:
        print(json.dumps({
            "ok": True,
            "version": "v5.2",
            "prefix_sha256_2026_12_30": compute_v5_2_prefix_sha256("2026-12-30"),
            "prefix_est_tokens": v5_2_prefix_token_count("2026-12-30"),
            "primary_bsct": PRIMARY_BSCT_V5_2_NAME,
            "data_dir": str(args.data_dir),
            "work_dir": str(args.work_dir),
        }, indent=2))
        return

    if args.rebuild_data or not train_jsonl.exists():
        print(f"[v5.2] Building rebalanced dataset -> {args.data_dir} (target_hf_rows={args.target_hf_rows})")
        build_v5_2_dataset(out_dir=args.data_dir, target_hf_rows=args.target_hf_rows)

    forwarded = [
        "--work-dir", str(args.work_dir),
        "--train-jsonl", str(train_jsonl),
        *passthrough,
    ]
    sys.argv = [sys.argv[0], *forwarded]
    _base_train.main()


if __name__ == "__main__":
    main()
