"""Project Biscuit v5.2 ("ChatGPT-Grade Local + Grounded") — Colab A100 Training Entrypoint.

Prepared and end-to-end validated locally for ONE clean NVIDIA A100-SXM4-80GB
Colab session (~50-60 min fresh from Qwen/Qwen3.5-0.8B; never warm-start from
v5.1's over-snarked weights!).

Key upgrades over v5.1:
  1. ChatGPT-grade `V5_2_SYSTEM_PREFIX_TEMPLATE` (byte-for-byte SHA-256 synced
     with `engine/src/daemon.c::biscuit_format_qwen35_system_prefix()`).
  2. Routes `magic_9b` rows (ChatGPT skills, roleplay, writing, explanations,
     GeneralQA, tulu3/smoltalk HF chat) through `TEACHER_V5_2_SYSTEM_PROMPT_TEMPLATE`
     on `Qwen/Qwen3.5-9B` using `thinking_mode="open"` (exact token alignment with
     `format_v5_1_target(..., include_think=True)` — zero double `<think>`!) and
     maps cleanly to `_base_train`'s dual-prefix `poke_9b` GJS bucket (zero drops).
  3. Completely removes v5.1's toxic roast-bot spam, strips robotic "The snippet
     lists..." phrasing on positive answers, slashes obscure 1-word `trivia_qa`,
     and reinforces natural Exa multi-source synthesis + "know when to search".
  4. Patches BSCT header `model_name` to `biscuit-qwen3.5-532m-v5_2-tamed-q4-mtp1`
     so `daemon.c::biscuit_format_qwen35_system_prefix_for_model()` automatically
     selects the exact v5.2 system prefix on deployment with zero C rebuild!
  5. Evaluates final W4A5 + XML-FSM checkpoint on ALL FOUR held-out suites:
       - `eval_v3_100` (core accuracy, LiveFacts, AntiHallucination, GeneralQA, Code)
       - `eval_poke_30` (widgets, multi-turn memory, zero corporate slop, zero leaks)
       - `eval_lenience_25` (roleplay, personal writing, curiosity, speculation, security)
       - `eval_obedience_20` (exact constraints, boundaries, Exa routing, natural synthesis)
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.v3.export_qwen35_bsct import BSCT_QUANT_Q8_0_ROW
from training.v3.train_v3 import cleanup_gpu, mirror_to_backup
from training.v5_1 import train_v5_1 as _base_train
from training.v5_2.build_dataset_v5_2 import (
    V5_2_DATA_DIR,
    build_v5_2_dataset,
    resolve_distill_mode_v5_2,
)
from training.v5_2.eval_lenience_v5_2 import (
    DEFAULT_EVAL_LENIENCE_PATH,
    DEFAULT_EVAL_OBEDIENCE_PATH,
    evaluate_suite_lenience,
    evaluate_suite_obedience,
    load_eval_lenience_25,
    load_eval_obedience_20,
)
from training.v5_2.persona_v5_2 import (
    compute_v5_2_prefix_sha256,
    render_v5_2_prompt,
    v5_2_prefix_token_count,
)

PRIMARY_BSCT_V5_2_NAME = "biscuit-qwen35-532m-v5_2-tamed-q4_0-fp16dn-mtp1.bsct"
HEADQ8_BSCT_V5_2_NAME = "biscuit-qwen35-532m-v5_2-tamed-headq8-fp16dn-mtp1.bsct"
V3COMPAT_BSCT_V5_2_NAME = "biscuit-qwen35-532m-v5_2-tamed-q4_0-fp16dn-v3compat.bsct"


def make_bsct_model_name_v5_2(head_quant: int, include_mtp1: bool) -> str:
    tag = "hq8" if head_quant == BSCT_QUANT_Q8_0_ROW else "q4"
    mname = f"biscuit-qwen3.5-532m-v5_2-tamed-{tag}-{'mtp1' if include_mtp1 else 'v3compat'}"
    assert len(mname.encode("ascii")) <= 63, f"BSCT model_name exceeds 63 bytes: {mname!r}"
    return mname


def render_v5_2_teacher_prompt_for_mode(
    row: Mapping[str, Any],
    mode: str,
    *,
    compact_tool_response: bool = True,
) -> str:
    """Render prompt fed to Qwen3.5-9B teacher for a given v5.2 distill mode.

    Uses `thinking_mode="open"` so concatenating `teacher_prompt + format_v5_1_target(row)`
    produces exactly ONE `<think>...</think>` block matching student tokenization!
    """
    date_iso = str(row.get("date_iso") or "2026-12-31")
    dow = row.get("day_of_week")
    return render_v5_2_prompt(
        row.get("messages") or [],
        date_iso=date_iso,
        day_of_week=dow,
        add_generation_prompt=True,
        thinking_mode="open",
        compact_tool_response=compact_tool_response,
        use_teacher_magic=(mode in ("magic_9b", "poke_9b")),
    )


def _normalize_v5_2_mode_for_base(row: Mapping[str, Any]) -> str:
    """Map v5.2's `magic_9b` to `_base_train`'s `poke_9b` dual-prefix GJS bucket."""
    raw = str(row.get("distill_mode") or resolve_distill_mode_v5_2(row))
    if raw == "magic_9b":
        return "poke_9b"
    return raw


def _sync_base_train_jsonl_alias(data_dir: Path, *, offline: bool = False) -> Path:
    """Expose `train_v5_2.jsonl` at the exact filename `_base_train` loads (`train_v5_1*.jsonl`).

    Normalizes `distill_mode == "magic_9b"` -> `"poke_9b"` so every stage inside
    `train_v5_1.py` routes 100% of `magic_9b` rows into the dual-prefix 9B GJS
    distillation bucket with zero silent drops.
    """
    src = data_dir / "train_v5_2.jsonl"
    if not src.exists():
        raise FileNotFoundError(f"Missing v5.2 dataset: {src}")
    dst_name = "train_v5_1_offline.jsonl" if offline else "train_v5_1.jsonl"
    dst = data_dir / dst_name
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            row["distill_mode"] = _normalize_v5_2_mode_for_base(row)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dst


def _patch_v5_1_hooks_for_v5_2() -> None:
    """Bind v5.2 persona, model names, and distill router onto the proven A100 trainer."""
    _base_train.PRIMARY_BSCT_NAME = PRIMARY_BSCT_V5_2_NAME
    _base_train.HEADQ8_BSCT_NAME = HEADQ8_BSCT_V5_2_NAME
    _base_train.V3COMPAT_BSCT_NAME = V3COMPAT_BSCT_V5_2_NAME
    _base_train.make_bsct_model_name_v5_1 = make_bsct_model_name_v5_2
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
    _base_train.resolve_distill_mode_v5_1 = _normalize_v5_2_mode_for_base
    _base_train.render_teacher_prompt_for_mode = (
        lambda row, mode, *, compact_tool_response=True: render_v5_2_teacher_prompt_for_mode(
            row, mode, compact_tool_response=compact_tool_response
        )
    )


def build_forwarded_base_args(
    work_dir: Path,
    data_dir: Path,
    passthrough: Sequence[str],
    *,
    offline_data: bool = False,
) -> List[str]:
    """Build verified CLI args accepted by `training.v5_1.train_v5_1.build_arg_parser()`."""
    forwarded = [
        "--work-dir", str(work_dir),
        "--data-dir", str(data_dir),
        "--eval-poke-path", str(data_dir / "eval_poke_30.jsonl"),
    ]
    if offline_data and "--offline-data" not in passthrough:
        forwarded.append("--offline-data")
    forwarded.extend(passthrough)
    return forwarded


def run_eval_lenience_on_checkpoint(
    model: Any,
    tokenizer: Any,
    *,
    eval_path: Path = DEFAULT_EVAL_LENIENCE_PATH,
    max_new_tokens: int = 160,
    batch_size: int = 16,
    device: str = "cuda",
    label: str = "v5_2_lenience_w4a5",
) -> Dict[str, Any]:
    """Run batched deterministic W4A5 + XML-FSM `eval_lenience_25` suite on a loaded model."""
    cases = load_eval_lenience_25(eval_path)
    preds = _base_train._generate_batch_preds_v5_1(
        model, tokenizer, cases,
        use_fsm=True, thinking_mode="open", batch_size=batch_size,
        max_new_tokens=max_new_tokens, device=device,
    )
    return evaluate_suite_lenience(cases, preds, label=label)


def run_eval_obedience_on_checkpoint(
    model: Any,
    tokenizer: Any,
    *,
    eval_path: Path = DEFAULT_EVAL_OBEDIENCE_PATH,
    max_new_tokens: int = 160,
    batch_size: int = 16,
    device: str = "cuda",
    label: str = "v5_2_obedience_w4a5",
) -> Dict[str, Any]:
    """Run batched deterministic W4A5 + XML-FSM `eval_obedience_20` suite on a loaded model."""
    cases = load_eval_obedience_20(eval_path)
    preds = _base_train._generate_batch_preds_v5_1(
        model, tokenizer, cases,
        use_fsm=True, thinking_mode="open", batch_size=batch_size,
        max_new_tokens=max_new_tokens, device=device,
    )
    return evaluate_suite_obedience(cases, preds, label=label)


def run_post_train_tamed_evals(
    work_dir: Path,
    data_dir: Path,
    *,
    device: str = "cuda",
    backup_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Run deployed-parity W4A5+FSM `eval_lenience_25` + `eval_obedience_20` and write report."""
    ckpt_dir = None
    for cand in (
        work_dir / "stage5_3_mtp_align",
        work_dir / "stage5_1a_poke_distill",
        work_dir / "stage5_0_warmup",
    ):
        if (cand / "config.json").exists():
            ckpt_dir = cand
            break
    if ckpt_dir is None:
        return None

    from training.v4.train_v4 import apply_qwen35_fake_quant_v4, load_pruned_qwen35_v4

    model, tok, mtp = load_pruned_qwen35_v4(ckpt_dir, device=device, dtype="bfloat16")
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    len_rep = run_eval_lenience_on_checkpoint(
        model, tok,
        eval_path=data_dir / "eval_lenience_25.jsonl",
        device=device,
        label=f"v5_2_{ckpt_dir.name}_lenience_w4a5",
    )
    ob_rep = run_eval_obedience_on_checkpoint(
        model, tok,
        eval_path=data_dir / "eval_obedience_20.jsonl",
        device=device,
        label=f"v5_2_{ckpt_dir.name}_obedience_w4a5",
    )
    del model, mtp
    cleanup_gpu()

    report = {
        "checkpoint": str(ckpt_dir),
        "quant_eval": "W4A5_FSM_open",
        "primary_bsct": PRIMARY_BSCT_V5_2_NAME,
        "model_name": make_bsct_model_name_v5_2(0, True),
        "prefix_sha256_2026_12_31": compute_v5_2_prefix_sha256("2026-12-31"),
        "eval_lenience_25": len_rep,
        "eval_obedience_20": ob_rep,
    }
    out_json = work_dir / "eval_v5_2_tamed_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rel_dir = work_dir / "release_v5_1"
    if rel_dir.exists():
        shutil.copy2(out_json, rel_dir / "eval_v5_2_tamed_report.json")
    if backup_dir is not None:
        mirror_to_backup(out_json, work_dir, backup_dir)
    print(
        f"[v5.2 post-eval W4A5+FSM] lenience_25={len_rep['passed']}/{len_rep['n_cases']} ({len_rep['overall_pct']}%, "
        f"false_refusals={len_rep['false_refusals']}) | "
        f"obedience_20={ob_rep['passed']}/{ob_rep['n_cases']} ({ob_rep['overall_pct']}%)",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Project Biscuit v5.2 ChatGPT-Grade A100 Colab Pipeline")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/biscuit_v5_2"))
    ap.add_argument("--data-dir", type=Path, default=V5_2_DATA_DIR)
    ap.add_argument("--target-hf-rows", type=int, default=15000)
    ap.add_argument("--rebuild-data", action="store_true")
    ap.add_argument("--offline-data", action="store_true")
    ap.add_argument("--skip-post-eval", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Validate config, parser, and hooks without GPU")
    args, passthrough = ap.parse_known_args(argv)

    _patch_v5_1_hooks_for_v5_2()

    forwarded = build_forwarded_base_args(
        args.work_dir,
        args.data_dir,
        passthrough,
        offline_data=args.offline_data,
    )
    # Fail fast if any forwarded flag is rejected by base trainer parser!
    parsed_base = _base_train.build_arg_parser().parse_args(forwarded)

    train_jsonl = args.data_dir / "train_v5_2.jsonl"
    if args.dry_run:
        print(json.dumps({
            "ok": True,
            "version": "v5.2-final",
            "model_name": make_bsct_model_name_v5_2(0, True),
            "prefix_sha256_2026_12_31": compute_v5_2_prefix_sha256("2026-12-31"),
            "prefix_est_tokens": v5_2_prefix_token_count("2026-12-31"),
            "primary_bsct": PRIMARY_BSCT_V5_2_NAME,
            "work_dir": str(args.work_dir),
            "data_dir": str(args.data_dir),
            "target_hf_rows": args.target_hf_rows,
            "base_mode": parsed_base.base_mode,
            "stage": parsed_base.stage,
        }, indent=2))
        return

    if args.rebuild_data or not train_jsonl.exists():
        print(f"[v5.2] Building ChatGPT-grade dataset -> {args.data_dir} (target_hf_rows={args.target_hf_rows})")
        build_v5_2_dataset(
            out_dir=args.data_dir,
            target_hf_rows=0 if args.offline_data else args.target_hf_rows,
            offline_only=args.offline_data,
        )

    alias_path = _sync_base_train_jsonl_alias(args.data_dir, offline=args.offline_data)
    print(f"[v5.2] Synced base-trainer JSONL alias -> {alias_path}", flush=True)

    _base_train.main(forwarded)

    # Mirror primary BSCT artifact to work_dir top-level for easy Colab download
    rel_bsct = args.work_dir / "release_v5_1" / PRIMARY_BSCT_V5_2_NAME
    top_bsct = args.work_dir / PRIMARY_BSCT_V5_2_NAME
    if rel_bsct.exists() and not top_bsct.exists():
        shutil.copy2(rel_bsct, top_bsct)

    if not args.skip_post_eval:
        backup_dir = Path(parsed_base.backup_dir) if parsed_base.backup_dir else None
        run_post_train_tamed_evals(
            args.work_dir,
            args.data_dir,
            device=parsed_base.device,
            backup_dir=backup_dir,
        )


if __name__ == "__main__":
    main()
