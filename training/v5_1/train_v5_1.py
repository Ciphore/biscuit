"""Project Biscuit v5.1 ("Edgy Poke + Rich Assistant") — Fast A100-80GB Training Pipeline.

Designed for ONE clean NVIDIA A100-SXM4-80GB Colab session (~42-50 min fresh
from ``Qwen/Qwen3.5-0.8B`` or ~28-34 min warm from an existing BF16 checkpoint):

  Stage 0     Vocab prune ``Qwen/Qwen3.5-0.8B`` -> exact 32,768 ``v4``/``v5`` vocab
              (accepts ``--keep-ids`` or reproduces deterministically via
              ``prune_qwen35_vocab_v4``), retains all 15 native ``mtp.*`` tensors,
              probes ``(hidden_source, concat_order)``. (~1 min)
  Stage 5.0   Fresh BF16 + MTP-1 Warmup (1 epoch, NO 9B teacher loaded,
              ``bs=12x2``, ``lr=3.5e-5``). Teaches compact Poke prefix, compact
              ``<tool_response>``, 7-tool XML, clapbacks, anti-pry, multi-turn
              memory/summary, music/recipe/youtube, and letter counting in BF16
              before W4A5 distillation! Skipped in ``--base-mode warm``. (~8 min)
  Stage 5.1a  4-Way Persona-Conditioned ``Qwen/Qwen3.5-9B`` W4A5 Logit Distill
              (1 epoch, ``gc=True, bs=8x3, lr=1.5e-5``, ``expandable_segments:True``):
                - ``poke_9b``:     0.55*GJS(s || 9B_PokePrompt) + 0.45*CE + MTP-1(9B)
                - ``factual_9b``:  0.50*GJS(s || 9B_CompactPoke) + 0.50*CE + MTP-1(9B)
                - ``anchor_only``: 0.65*CE + 0.35*KL(s || warmup_anchor) + MTP-1(s)
                - ``ce_only``:     1.00*CE + MTP-1(s)  (pure sharp clapbacks/anti-pry/
                                   multi-turn summaries/letter counts!)
              (~18-22 min + ~3 min dual eval)
  Stage 5.3   Frozen-backbone ``9B``-guided + student-matched ``MTP-1`` W4A5 alignment
              (``4,800`` rows, dual-prefix aligned for ``poke_9b``, backbone norm
              strictly verified untouched!). (~5 min)
  Stage 5.4   Final ``W4A5`` & ``W4A8`` FSM eval on BOTH ``eval_v3_100`` AND
              ``eval_poke_30`` + 40-prompt live ``MTP-1`` acceptance + BSCT v4 export:
              ``biscuit-qwen35-532m-v5_1-poke-q4_0-fp16dn-mtp1.bsct`` (primary),
              ``headq8``, ``v3compat``, plus ``biscuit_v5_1_primary.tar``! (~7 min)

Explicitly SKIPS ``v5``'s counterproductive Stage 5.1b on-policy GKD (85% -> 71%)
and slow Stage 5.2 GRPO by default, saving ~25 min while preserving peak accuracy!
"""

from __future__ import annotations

import os

# Must be set before importing torch/CUDA allocator.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime as _dt
import json
import math
import random
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from training.v3.eval_v3 import (
    DEFAULT_EVAL_V3_PATH,
    compare_eval_v3_stages,
    evaluate_suite_v3,
    load_eval_v3_100,
)
from training.v3.export_qwen35_bsct import (
    BSCT_ACT_Q5,
    BSCT_KV_Q8_0,
    BSCT_QUANT_Q4_0_TILE,
    BSCT_QUANT_Q8_0_ROW,
    SafetensorsReader,
    build_vocab_table_from_keep,
)
from training.v3.qwen35_format_v3 import (
    Qwen35XMLToolFSM,
    TOK_ENDOFTEXT,
)
from training.v3.train_v3 import (
    _import_qwen35_classes,
    _special_eos_ids,
    build_pruned_tokenizer_json,
    cleanup_gpu,
    get_vram_gib,
    load_jsonl,
    load_pruned_tokenizer,
    mirror_to_backup,
    restore_from_backup,
    set_seed,
)
from training.v4.export_qwen35_bsct_v4 import (
    BSCT_VERSION_V3,
    BSCT_VERSION_V4,
    write_bsct_v4_file,
)
from training.v4.mtp_qwen35 import (
    build_torch_mtp1_module,
    compute_mtp_loss,
    measure_mtp_acceptance,
    probe_mtp_input_convention,
)
from training.v4.train_v4 import (
    _make_length_bucketed_batches,
    apply_mtp_fake_quant_v4,
    apply_qwen35_fake_quant_v4,
    assert_a100_gpu,
    load_pruned_qwen35_v4,
    save_clean_qwen35_v4,
)
from training.v4.vocab_v4 import prune_qwen35_vocab_v4
from training.v5.train_v5 import (
    _backbone_hiddens_no_lm_head,
    _is_valid_v4_ckpt,
    _load_keep_ids,
    _slice_mtp_indices,
)
from training.v5_1.eval_poke import (
    DEFAULT_EVAL_POKE_PATH,
    V5_1_DATA_DIR,
    evaluate_suite_poke,
    format_eval_poke_md,
    load_eval_poke_30,
)
from training.v5_1.persona_v5_1 import (
    compute_poke_prefix_sha256,
    format_v5_1_target,
    poke_prefix_token_count,
    render_v5_1_prompt,
)
from training.v5_1.teacher_9b_v5_1 import (
    DEFAULT_TEACHER_REPO,
    align_teacher_response_ids,
    compute_dual_prefix_response_slice,
    forward_kl_loss,
    generalized_jsd_loss,
    load_sliced_qwen35_teacher,
    render_teacher_prompt_for_mode,
    resolve_distill_mode_v5_1,
)

# Canonical v5.1 primary artifact name
PRIMARY_BSCT_NAME = "biscuit-qwen35-532m-v5_1-poke-q4_0-fp16dn-mtp1.bsct"
HEADQ8_BSCT_NAME = "biscuit-qwen35-532m-v5_1-poke-headq8-fp16dn-mtp1.bsct"
V3COMPAT_BSCT_NAME = "biscuit-qwen35-532m-v5_1-poke-q4_0-fp16dn-v3compat.bsct"
DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"


# ---------------------------------------------------------------------------
# Pure-Python Helpers (zero-GPU testable)
# ---------------------------------------------------------------------------

def _load_report_v5_1(work_dir: Path) -> Dict[str, Any]:
    p = work_dir / "eval_v5_1_report.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "stages": {},
        "poke_stages": {},
        "decisions": {},
        "exports": {},
        "mtp": {},
        "teacher": {},
        "persona": {
            "prefix_est_tokens": poke_prefix_token_count(),
            "prefix_sha256_2026_12_30": compute_poke_prefix_sha256("2026-12-30"),
        },
    }


def _save_report_v5_1(work_dir: Path, rep: Mapping[str, Any]) -> None:
    (work_dir / "eval_v5_1_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")


def make_bsct_model_name_v5_1(head_quant: int, include_mtp1: bool) -> str:
    tag = "hq8" if head_quant == BSCT_QUANT_Q8_0_ROW else "q4"
    mname = f"biscuit-qwen3.5-532m-v5_1-poke-{tag}-{'mtp1' if include_mtp1 else 'v3compat'}"
    assert len(mname.encode("ascii")) <= 63, f"BSCT model_name exceeds 63 bytes: {mname!r}"
    return mname


def estimate_v5_1_runtime_minutes(*, base_mode: str = "fresh", n_train_rows: int = 22000) -> Dict[str, float]:
    """Return realistic A100-SXM4-80GB stage runtime estimates (minutes)."""
    scale = max(0.25, float(n_train_rows) / 22000.0)
    s0 = 1.0 if base_mode == "fresh" else 0.0
    s5_0 = round(8.0 * scale, 1) if base_mode == "fresh" else 0.0
    s5_1a = round(20.0 * scale, 1)
    s5_1a_eval = 3.0
    s5_3 = 5.5
    s5_4 = 7.0
    total = round(s0 + s5_0 + s5_1a + s5_1a_eval + s5_3 + s5_4, 1)
    return {
        "stage0_prune_min": s0,
        "stage5_0_warmup_min": s5_0,
        "stage5_1a_distill_min": s5_1a,
        "stage5_1a_eval_min": s5_1a_eval,
        "stage5_3_mtp_align_min": s5_3,
        "stage5_4_eval_export_min": s5_4,
        "total_min": total,
    }


def _tokenize_sft_rows_v5_1(
    tok: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_len: int = 1024,
    build_teacher_prefix: bool = True,
) -> List[Tuple[List[int], List[int], str, Optional[List[int]]]]:
    """Tokenize rows into ``(s_prompt_ids, resp_ids, distill_mode, t_prompt_ids_or_None)``."""
    out: List[Tuple[List[int], List[int], str, Optional[List[int]]]] = []
    for r in rows:
        mode = str(r.get("distill_mode") or resolve_distill_mode_v5_1(r))
        p_str = render_v5_1_prompt(
            r["messages"],
            date_iso=r["date_iso"],
            day_of_week=r["day_of_week"],
            add_generation_prompt=True,
            thinking_mode="open",
            compact_tool_response=True,
        )
        t_str = format_v5_1_target(r, include_think=True)
        p_ids = list(tok.encode(p_str, add_special_tokens=False))
        r_ids = list(tok.encode(t_str, add_special_tokens=False))
        if not p_ids or not r_ids:
            continue
        if len(p_ids) + len(r_ids) > max_len:
            keep_p = max(64, max_len - len(r_ids))
            p_ids = p_ids[-keep_p:]
        tp_ids: Optional[List[int]] = None
        if build_teacher_prefix and mode == "poke_9b":
            tp_str = render_teacher_prompt_for_mode(r, mode, compact_tool_response=True)
            raw_tp = list(tok.encode(tp_str, add_special_tokens=False))
            tp_ids, _ = align_teacher_response_ids(r_ids, raw_tp, max_len=max_len)
        out.append((p_ids, r_ids, mode, tp_ids))
    return out


# ---------------------------------------------------------------------------
# Dual Evaluator (eval_v3_100 + eval_poke_30 under v5.1 Poke prompt!)
# ---------------------------------------------------------------------------

def _generate_batch_preds_v5_1(
    model: Any,
    tok: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    use_fsm: bool = False,
    thinking_mode: str = "open",
    batch_size: int = 24,
    max_new_tokens: int = 160,
    device: str = "cuda",
) -> List[str]:
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    cfg_obj = getattr(model, "config", None)
    prev_use_cache = getattr(cfg_obj, "use_cache", None) if cfg_obj is not None else None
    if was_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if cfg_obj is not None and hasattr(cfg_obj, "use_cache"):
        cfg_obj.use_cache = True
    model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "left"
    eos_ids = _special_eos_ids(tok)
    stop_set = set(eos_ids)
    base_fsm = Qwen35XMLToolFSM.from_hf_tokenizer(tok, allow_think=(thinking_mode == "open")) if use_fsm else None

    class _BatchXMLFSM(LogitsProcessor):
        def __init__(self, b: int) -> None:
            assert base_fsm is not None
            self.fsms = [base_fsm.clone() for _ in range(b)]
            self.started = False

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            if self.started:
                for i, tid in enumerate(input_ids[:, -1].tolist()):
                    self.fsms[i].feed_token(int(tid))
            else:
                self.started = True
            for i, fsm in enumerate(self.fsms):
                fsm.apply_mask(scores[i], inplace=True)
            return scores

    preds: List[str] = []
    try:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            prompts = [
                render_v5_1_prompt(
                    r["messages"],
                    date_iso=r["date_iso"],
                    day_of_week=r["day_of_week"],
                    add_generation_prompt=True,
                    thinking_mode=thinking_mode,
                    compact_tool_response=True,
                )
                for r in batch
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            gen_kw: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "use_cache": True,
                "pad_token_id": tok.pad_token_id,
                "eos_token_id": eos_ids,
            }
            if base_fsm is not None:
                gen_kw["logits_processor"] = LogitsProcessorList([_BatchXMLFSM(len(batch))])
            with torch.no_grad():
                out = model.generate(**enc, **gen_kw)
            for seq in out[:, in_len:]:
                clean: List[int] = []
                for tid in seq.tolist():
                    if tid in stop_set or tid == tok.pad_token_id:
                        break
                    clean.append(int(tid))
                preds.append(tok.decode(clean, skip_special_tokens=False).strip())
    finally:
        tok.padding_side = prev_side
        if cfg_obj is not None and prev_use_cache is not None and hasattr(cfg_obj, "use_cache"):
            cfg_obj.use_cache = prev_use_cache
        if was_gc and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
    return preds


def _eval_dual_v5_1(
    model: Any,
    tok: Any,
    eval_v3_rows: Sequence[Mapping[str, Any]],
    eval_poke_rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
    use_fsm: bool = True,
    batch_size: int = 24,
    device: str = "cuda",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.time()
    p_v3 = _generate_batch_preds_v5_1(
        model, tok, eval_v3_rows, use_fsm=use_fsm, batch_size=batch_size, device=device,
    )
    rep_v3 = evaluate_suite_v3(eval_v3_rows, p_v3, label=label)
    rep_v3["use_fsm"] = use_fsm
    rep_v3["thinking_mode"] = "open"
    rep_v3["eval_seconds"] = round(time.time() - t0, 2)

    t1 = time.time()
    p_poke = _generate_batch_preds_v5_1(
        model, tok, eval_poke_rows, use_fsm=use_fsm, batch_size=batch_size, max_new_tokens=140, device=device,
    )
    rep_poke = evaluate_suite_poke(eval_poke_rows, p_poke, label=label)
    rep_poke["eval_seconds"] = round(time.time() - t1, 2)

    print(
        f"  [{label}] v3={rep_v3['overall_pct']:.1f}% ({rep_v3['passed']}/100) cats={rep_v3['category_counts']} "
        f"| poke={rep_poke['overall_pct']:.1f}% ({rep_poke['passed']}/30) slop={rep_poke['slop_count']} leaks={rep_poke['leak_count']}",
        flush=True,
    )
    return rep_v3, rep_poke


# ---------------------------------------------------------------------------
# Stage 0: Prune Qwen/Qwen3.5-0.8B -> Exact 32,768 Vocab + Retain 15 MTP-1
# ---------------------------------------------------------------------------

def run_stage0_v5_1(args: argparse.Namespace, work_dir: Path) -> Path:
    import torch
    from huggingface_hub import snapshot_download

    out_dir = work_dir / "stage0_pruned"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== STAGE 0 (v5.1): Prune {args.base_model} -> {args.vocab_size} + Retain 15 MTP-1 ===", flush=True)

    raw_dir = Path(args.base_model) if Path(args.base_model).exists() else Path(snapshot_download(args.base_model))
    cfg_raw = json.loads((raw_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = dict(cfg_raw["text_config"])
    tok_json = json.loads((raw_dir / "tokenizer.json").read_text(encoding="utf-8"))

    if args.keep_ids and Path(args.keep_ids).exists():
        kmeta = json.loads(Path(args.keep_ids).read_text(encoding="utf-8"))
        keep_ids = [int(x) for x in kmeta["keep_ids"]]
        vocab_stats = kmeta.get("vocab_stats", {"source": str(args.keep_ids)})
        print(f"  [vocab] Loaded exact keep_ids from {args.keep_ids} (len={len(keep_ids)})", flush=True)
    else:
        keep_ids, vocab_stats = prune_qwen35_vocab_v4(
            tok_json, target_vocab_size=args.vocab_size, multilingual_reserve=args.multilingual_reserve,
        )
        print(f"  [vocab] Reproduced exact v4 prune (len={len(keep_ids)})", flush=True)

    pruned_tok_json, sp_map = build_pruned_tokenizer_json(tok_json, keep_ids)
    (out_dir / "tokenizer.json").write_text(json.dumps(pruned_tok_json, ensure_ascii=False), encoding="utf-8")
    (out_dir / "keep_ids.json").write_text(
        json.dumps({"keep_ids": keep_ids, "special_token_map": sp_map, "vocab_stats": vocab_stats}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "source_tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")

    tcfg["vocab_size"] = len(keep_ids)
    tcfg["tie_word_embeddings"] = True
    tcfg["eos_token_id"] = sp_map[TOK_ENDOFTEXT]
    tcfg["pad_token_id"] = sp_map[TOK_ENDOFTEXT]
    tcfg["dtype"] = "bfloat16"
    tcfg["use_cache"] = True

    Qwen3_5TextConfig, Qwen3_5ForCausalLM = _import_qwen35_classes()
    text_cfg = Qwen3_5TextConfig(**tcfg)
    text_cfg._attn_implementation = "sdpa"
    model = Qwen3_5ForCausalLM(text_cfg).to(dtype=torch.bfloat16)

    keep_arr = np.array(keep_ids, dtype=np.int64)
    with SafetensorsReader(raw_dir) as r:
        src_keys = set(r.keys())
        emb_full = r.get_f32("model.language_model.embed_tokens.weight")
        emb_p = np.zeros((len(keep_ids), int(tcfg["hidden_size"])), dtype=np.float32)
        valid = keep_arr < emb_full.shape[0]
        emb_p[valid] = emb_full[keep_arr[valid]]
        with torch.no_grad():
            model.model.embed_tokens.weight.copy_(torch.from_numpy(emb_p).to(dtype=torch.bfloat16))
        for name, param in model.named_parameters():
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
                continue
            src_name = f"model.language_model.{name[len('model.'):]}" if name.startswith("model.") else f"model.language_model.{name}"
            if src_name not in src_keys:
                raise KeyError(f"Missing backbone key {src_name!r} for {name!r}")
            arr = r.get_f32(src_name)
            with torch.no_grad():
                param.copy_(torch.from_numpy(arr).to(dtype=torch.bfloat16))

    model.tie_weights()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    model.save_pretrained(out_dir, safe_serialization=True)

    mtp = build_torch_mtp1_module(tcfg, hidden_source="post_final_norm", concat_order="emb_hid").to(dtype=torch.bfloat16)
    loaded_mtp = mtp.load_from_hf_safetensors(raw_dir, dtype=torch.bfloat16)
    assert loaded_mtp == 15, f"expected 15 MTP-1 tensors, got {loaded_mtp}"

    tok = load_pruned_tokenizer(out_dir)
    model.to(args.device)
    mtp.to(args.device)
    probe_text = (
        render_v5_1_prompt(
            [{"role": "user", "content": "Quick check: what is 2+2?"}],
            date_iso="2026-12-30", day_of_week="Wednesday",
        )
        + "4.<|im_end|>"
    )
    enc_p = tok([probe_text], return_tensors="pt", padding=True, add_special_tokens=False).to(args.device)
    probe_res = probe_mtp_input_convention(model, mtp, enc_p["input_ids"], enc_p["attention_mask"])
    mtp.save_checkpoint(out_dir)
    print(f"  [MTP-1 probe] {json.dumps(probe_res)}", flush=True)

    rep = _load_report_v5_1(work_dir)
    rep["stage0"] = {"vocab_size": len(keep_ids), "loaded_mtp1": loaded_mtp, "mtp_probe": probe_res}
    _save_report_v5_1(work_dir, rep)

    del model, mtp
    cleanup_gpu()
    return out_dir


# ---------------------------------------------------------------------------
# Stage 5.0: Fast BF16 + MTP-1 Warmup (fresh mode only; NO 9B teacher loaded!)
# ---------------------------------------------------------------------------

def run_stage5_0_warmup(
    args: argparse.Namespace,
    work_dir: Path,
    src_dir: Path,
    eval_v3_rows: Sequence[Mapping[str, Any]],
    eval_poke_rows: Sequence[Mapping[str, Any]],
) -> Path:
    import torch
    import torch.nn.functional as F

    out_dir = work_dir / "stage5_0_warmup"
    train_name = "train_v5_1_offline.jsonl" if args.offline_data else "train_v5_1.jsonl"
    train_rows = load_jsonl(Path(args.data_dir) / train_name)
    print(f"\n=== STAGE 5.0 (v5.1): Fast BF16 + MTP-1 Warmup (rows={len(train_rows)}, ep={args.warmup_epochs}, lr={args.warmup_lr}) ===", flush=True)

    model, tok, mtp = load_pruned_qwen35_v4(
        src_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing,
    )
    assert mtp is not None, f"{src_dir} missing mtp_head.pt!"

    examples = _tokenize_sft_rows_v5_1(tok, train_rows, max_len=args.max_seq_len, build_teacher_prefix=False)
    params = list(model.parameters()) + list(mtp.parameters())
    opt = torch.optim.AdamW(params, lr=args.warmup_lr, weight_decay=0.01, betas=(0.9, 0.95))
    bs = max(1, args.warmup_batch_size)
    ga = max(1, args.warmup_grad_accum)
    micro_per_ep = math.ceil(len(examples) / bs)
    total_steps = math.ceil(micro_per_ep / ga) * args.warmup_epochs
    warm = max(10, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    model.config.use_cache = False
    model.train()
    mtp.train()
    for ep in range(args.warmup_epochs):
        batches = _make_length_bucketed_batches(examples, bs)
        ce_hist, mtp_hist = [], []
        opt.zero_grad(set_to_none=True)
        for m_idx, batch in enumerate(batches):
            max_l = max(len(p) + len(r) for p, r, _, _ in batch)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
            att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, _, _) in enumerate(batch):
                seq = p_ids + r_ids
                inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                att[b, : len(seq)] = 1

            sel_h, post_h, embeds = _backbone_hiddens_no_lm_head(model, inp, att, hidden_source=mtp.hidden_source)
            h_sl, tg_sl, r_lens, valid_bs = [], [], [], []
            for b, (p_ids, r_ids, _, _) in enumerate(batch):
                pl, rl = len(p_ids), len(r_ids)
                if pl < 1 or rl < 1:
                    continue
                h_sl.append(post_h[b, pl - 1 : pl - 1 + rl, :])
                tg_sl.append(torch.tensor(r_ids, dtype=torch.long, device=args.device))
                r_lens.append(rl)
                valid_bs.append(b)
            if not h_sl:
                continue
            s_cat = model.lm_head(torch.cat(h_sl, dim=0))
            tg_cat = torch.cat(tg_sl, dim=0)
            ce = F.cross_entropy(s_cat.float(), tg_cat)
            loss = ce
            ce_hist.append(float(ce.item()))

            if args.lambda_mtp_anchor > 0.0 and sel_h.shape[1] >= 3:
                s_views = list(torch.split(s_cat.detach(), r_lens, dim=0))
                m_h = mtp(sel_h[:, :-2, :], embeds[:, 1:-1, :], attention_mask=att[:, 1:-1], lm_head=None)["hidden_states"]
                mh_sl, ms_sl, mtg_sl = [], [], []
                for li, b in enumerate(valid_bs):
                    p_ids, r_ids, _, _ = batch[b]
                    sl = _slice_mtp_indices(len(p_ids), len(r_ids), m_h.shape[1])
                    if sl is None:
                        continue
                    t0, t1, j0 = sl
                    n = t1 - t0
                    mh_sl.append(m_h[b, t0:t1, :])
                    ms_sl.append(s_views[li][j0 : j0 + n])
                    mtg_sl.append(torch.tensor(r_ids[j0 : j0 + n], dtype=torch.long, device=args.device))
                if mh_sl:
                    m_log = model.lm_head(torch.cat(mh_sl, dim=0))
                    ml, mm = compute_mtp_loss(m_log, torch.cat(ms_sl, dim=0), torch.cat(mtg_sl, dim=0), kl_weight=0.5, ce_weight=0.5, temperature=1.0)
                    loss = loss + args.lambda_mtp_anchor * ml
                    mtp_hist.append(mm["mtp_loss"])

            win = min(ga, micro_per_ep - (m_idx // ga) * ga)
            (loss / float(win)).backward()
            if ((m_idx + 1) % ga == 0) or (m_idx + 1 == micro_per_ep):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if ((m_idx + 1) % 250 == 0) or (m_idx + 1 == micro_per_ep):
                print(
                    f"  S5.0 ep{ep+1} {m_idx+1}/{micro_per_ep}: "
                    f"ce={np.mean(ce_hist[-100:]):.4f} mtp={np.mean(mtp_hist[-100:]) if mtp_hist else 0.0:.4f}",
                    flush=True,
                )

    del opt, sched
    cleanup_gpu()
    save_clean_qwen35_v4(model, mtp, out_dir, src_dir=src_dir)
    if not args.skip_warmup_eval:
        v3_r, pk_r = _eval_dual_v5_1(
            model, tok, eval_v3_rows, eval_poke_rows,
            label="S5_0_Warmup_BF16", use_fsm=True, batch_size=args.eval_batch_size, device=args.device,
        )
        rep = _load_report_v5_1(work_dir)
        rep["stages"]["S5_0_Warmup_BF16"] = v3_r
        rep["poke_stages"]["S5_0_Warmup_BF16"] = pk_r
        _save_report_v5_1(work_dir, rep)

    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v5_1_report.json", work_dir, backup_dir)
    del model, mtp
    cleanup_gpu()
    return out_dir


# ---------------------------------------------------------------------------
# Stage 5.1a: 4-Way Persona-Conditioned Qwen3.5-9B W4A5 Logit Distillation
# ---------------------------------------------------------------------------

def _run_mtp_on_subset(
    mtp: Any,
    model: Any,
    sel_h: Any,
    embeds: Any,
    att: Any,
    batch: Sequence[Tuple[List[int], List[int], str, Optional[List[int]]]],
    indices: Sequence[int],
    ref_resp_logits: Sequence[Any],
    device: str,
    *,
    temperature: float,
) -> Tuple[Optional[Any], float]:
    import torch

    if not indices or sel_h.shape[1] < 3:
        return None, 0.0
    idx_t = torch.tensor(list(indices), dtype=torch.long, device=device)
    m_h = mtp(sel_h[idx_t, :-2, :], embeds[idx_t, 1:-1, :], attention_mask=att[idx_t, 1:-1], lm_head=None)["hidden_states"]
    h_sl, r_sl, tg_sl = [], [], []
    for li, b in enumerate(indices):
        p_ids, r_ids, _, _ = batch[b]
        sl = _slice_mtp_indices(len(p_ids), len(r_ids), m_h.shape[1])
        if sl is None:
            continue
        t0, t1, j0 = sl
        n = t1 - t0
        h_sl.append(m_h[li, t0:t1, :])
        r_sl.append(ref_resp_logits[li][j0 : j0 + n])
        tg_sl.append(torch.tensor(r_ids[j0 : j0 + n], dtype=torch.long, device=device))
    if not h_sl:
        return None, 0.0
    m_log = model.lm_head(torch.cat(h_sl, dim=0))
    ml, mm = compute_mtp_loss(m_log, torch.cat(r_sl, dim=0), torch.cat(tg_sl, dim=0), kl_weight=0.5, ce_weight=0.5, temperature=temperature)
    return ml, float(mm["mtp_loss"])


def run_stage5_1a_v5_1(
    args: argparse.Namespace,
    work_dir: Path,
    start_dir: Path,
    eval_v3_rows: Sequence[Mapping[str, Any]],
    eval_poke_rows: Sequence[Mapping[str, Any]],
) -> Path:
    import torch
    import torch.nn.functional as F

    out_dir = work_dir / "stage5_1a_poke_distill"
    train_name = "train_v5_1_offline.jsonl" if args.offline_data else "train_v5_1.jsonl"
    train_rows = load_jsonl(Path(args.data_dir) / train_name)

    mode_cnt: Dict[str, int] = {}
    for r in train_rows:
        m = str(r.get("distill_mode") or resolve_distill_mode_v5_1(r))
        mode_cnt[m] = mode_cnt.get(m, 0) + 1
    print(
        f"\n=== STAGE 5.1a (v5.1): 4-Way Persona-Conditioned 9B W4A5 Distillation "
        f"(src={start_dir.name}, rows={len(train_rows)}, modes={mode_cnt}) ===",
        flush=True,
    )

    keep_ids = _load_keep_ids(start_dir)
    model, tok, mtp = load_pruned_qwen35_v4(
        start_dir, device=args.device, dtype="bfloat16", grad_checkpointing=args.grad_checkpointing,
    )
    assert mtp is not None, f"{start_dir} missing mtp_head.pt!"

    anchor_model, _, _ = load_pruned_qwen35_v4(start_dir, device=args.device, dtype="bfloat16")
    anchor_model.eval()
    for p in anchor_model.parameters():
        p.requires_grad_(False)
    apply_qwen35_fake_quant_v4(anchor_model, head_mode="q4_0", act_mode="q5")

    print(f"  [teacher] Loading sliced {args.teacher_model} (V={len(keep_ids)}) ...", flush=True)
    teacher_9b, t_info = load_sliced_qwen35_teacher(args.teacher_model, keep_ids, device=args.device, dtype="bfloat16")
    print(f"  [teacher] Ready: {json.dumps(t_info)}", flush=True)

    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    apply_mtp_fake_quant_v4(mtp, act_mode="q5")

    examples = _tokenize_sft_rows_v5_1(tok, train_rows, max_len=args.max_seq_len, build_teacher_prefix=True)
    params = list(model.parameters()) + list(mtp.parameters())
    opt = torch.optim.AdamW(params, lr=args.distill_lr, weight_decay=0.01, betas=(0.9, 0.95))
    bs = max(1, args.distill_batch_size)
    ga = max(1, args.distill_grad_accum)
    micro_per_ep = math.ceil(len(examples) / bs)
    total_steps = math.ceil(micro_per_ep / ga) * args.distill_epochs
    warm = max(10, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warm if s < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    model.config.use_cache = False
    model.train()
    mtp.train()
    for ep in range(args.distill_epochs):
        batches = _make_length_bucketed_batches(examples, bs)
        hist = {"poke": [], "fact": [], "anc": [], "ce_only": [], "mtp": []}
        opt.zero_grad(set_to_none=True)
        for m_idx, batch in enumerate(batches):
            max_l = max(len(p) + len(r) for p, r, _, _ in batch)
            inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
            att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
            for b, (p_ids, r_ids, _, _) in enumerate(batch):
                seq = p_ids + r_ids
                inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
                att[b, : len(seq)] = 1

            idx_poke = [b for b, (p, r, m, tp) in enumerate(batch) if m == "poke_9b" and len(p) >= 1 and len(r) >= 1 and tp]
            idx_fact = [b for b, (p, r, m, _) in enumerate(batch) if m == "factual_9b" and len(p) >= 1 and len(r) >= 1]
            idx_anc = [b for b, (p, r, m, _) in enumerate(batch) if m == "anchor_only" and len(p) >= 1 and len(r) >= 1]
            idx_ce = [b for b, (p, r, m, _) in enumerate(batch) if m == "ce_only" and len(p) >= 1 and len(r) >= 1]

            total_tok = max(1, sum(len(batch[b][1]) for b in (idx_poke + idx_fact + idx_anc + idx_ce)))
            if total_tok == 0 or not (idx_poke or idx_fact or idx_anc or idx_ce):
                continue

            sel_h, s_post_h, embeds = _backbone_hiddens_no_lm_head(model, inp, att, hidden_source=mtp.hidden_source)
            bb_loss: Optional[Any] = None
            mtp_loss: Optional[Any] = None

            def _add_bb(term: Any) -> None:
                nonlocal bb_loss
                bb_loss = term if bb_loss is None else (bb_loss + term)

            def _add_mtp(term: Any) -> None:
                nonlocal mtp_loss
                mtp_loss = term if mtp_loss is None else (mtp_loss + term)

            # 1. POKE_9B: Dual-prefix alignment (teacher gets TEACHER_POKE_SYSTEM_PROMPT!)
            if idx_poke:
                max_tp_l = max(len(batch[b][3]) + len(batch[b][1]) for b in idx_poke)  # type: ignore[arg-type]
                t_inp = torch.full((len(idx_poke), max_tp_l), tok.pad_token_id, dtype=torch.long, device=args.device)
                t_att = torch.zeros((len(idx_poke), max_tp_l), dtype=torch.long, device=args.device)
                for li, b in enumerate(idx_poke):
                    seq_t = batch[b][3] + batch[b][1]  # type: ignore[operator]
                    t_inp[li, : len(seq_t)] = torch.tensor(seq_t, dtype=torch.long, device=args.device)
                    t_att[li, : len(seq_t)] = 1
                with torch.no_grad():
                    t_h = teacher_9b.model(input_ids=t_inp, attention_mask=t_att, use_cache=False).last_hidden_state
                sh_sl, th_sl, tg_sl, r_lens = [], [], [], []
                for li, b in enumerate(idx_poke):
                    s_pl, t_pl, rl = len(batch[b][0]), len(batch[b][3]), len(batch[b][1])  # type: ignore[arg-type]
                    sl = compute_dual_prefix_response_slice(s_pl, t_pl, rl)
                    assert sl is not None
                    s0, s1, t0, t1 = sl
                    sh_sl.append(s_post_h[b, s0:s1, :])
                    th_sl.append(t_h[li, t0:t1, :])
                    tg_sl.append(torch.tensor(batch[b][1], dtype=torch.long, device=args.device))
                    r_lens.append(rl)
                with torch.no_grad():
                    t_cat = teacher_9b.lm_head(torch.cat(th_sl, dim=0))
                del t_h, th_sl, t_inp, t_att
                s_cat = model.lm_head(torch.cat(sh_sl, dim=0))
                tg_cat = torch.cat(tg_sl, dim=0)
                l_jsd = generalized_jsd_loss(s_cat, t_cat, beta=args.jsd_beta, temperature=args.distill_temp)
                l_ce = F.cross_entropy(s_cat.float(), tg_cat)
                w = float(sum(r_lens)) / float(total_tok)
                _add_bb(w * (0.55 * l_jsd + 0.45 * l_ce))
                hist["poke"].append(float(l_jsd.item()))
                if args.lambda_mtp_9b > 0.0:
                    ml, mv = _run_mtp_on_subset(
                        mtp, model, sel_h, embeds, att, batch, idx_poke,
                        list(torch.split(t_cat, r_lens, dim=0)), args.device, temperature=args.distill_temp,
                    )
                    if ml is not None:
                        _add_mtp((w * args.lambda_mtp_9b) * ml)
                        hist["mtp"].append(mv)
                del t_cat, s_cat, tg_cat, sh_sl

            # 2. FACTUAL_9B: Shared compact Poke prefix (zero extra tokens!)
            if idx_fact:
                if_t = torch.tensor(idx_fact, dtype=torch.long, device=args.device)
                max_lf = max(len(batch[b][0]) + len(batch[b][1]) for b in idx_fact)
                with torch.no_grad():
                    tf_h = teacher_9b.model(input_ids=inp[if_t, :max_lf], attention_mask=att[if_t, :max_lf], use_cache=False).last_hidden_state
                sh_sl, th_sl, tg_sl, r_lens = [], [], [], []
                for li, b in enumerate(idx_fact):
                    pl, rl = len(batch[b][0]), len(batch[b][1])
                    sh_sl.append(s_post_h[b, pl - 1 : pl - 1 + rl, :])
                    th_sl.append(tf_h[li, pl - 1 : pl - 1 + rl, :])
                    tg_sl.append(torch.tensor(batch[b][1], dtype=torch.long, device=args.device))
                    r_lens.append(rl)
                with torch.no_grad():
                    t_cat = teacher_9b.lm_head(torch.cat(th_sl, dim=0))
                del tf_h, th_sl
                s_cat = model.lm_head(torch.cat(sh_sl, dim=0))
                tg_cat = torch.cat(tg_sl, dim=0)
                l_jsd = generalized_jsd_loss(s_cat, t_cat, beta=args.jsd_beta, temperature=args.distill_temp)
                l_ce = F.cross_entropy(s_cat.float(), tg_cat)
                w = float(sum(r_lens)) / float(total_tok)
                _add_bb(w * (0.50 * l_jsd + 0.50 * l_ce))
                hist["fact"].append(float(l_jsd.item()))
                if args.lambda_mtp_9b > 0.0:
                    ml, mv = _run_mtp_on_subset(
                        mtp, model, sel_h, embeds, att, batch, idx_fact,
                        list(torch.split(t_cat, r_lens, dim=0)), args.device, temperature=args.distill_temp,
                    )
                    if ml is not None:
                        _add_mtp((w * args.lambda_mtp_9b) * ml)
                        hist["mtp"].append(mv)
                del t_cat, s_cat, tg_cat, sh_sl

            # 3. ANCHOR_ONLY: Protect exact 7-tool XML, compact widgets, abstention & safety!
            if idx_anc:
                ia_t = torch.tensor(idx_anc, dtype=torch.long, device=args.device)
                max_la = max(len(batch[b][0]) + len(batch[b][1]) for b in idx_anc)
                with torch.no_grad():
                    ah = anchor_model.model(input_ids=inp[ia_t, :max_la], attention_mask=att[ia_t, :max_la], use_cache=False).last_hidden_state
                sh_sl, ah_sl, tg_sl, r_lens = [], [], [], []
                for li, b in enumerate(idx_anc):
                    pl, rl = len(batch[b][0]), len(batch[b][1])
                    sh_sl.append(s_post_h[b, pl - 1 : pl - 1 + rl, :])
                    ah_sl.append(ah[li, pl - 1 : pl - 1 + rl, :])
                    tg_sl.append(torch.tensor(batch[b][1], dtype=torch.long, device=args.device))
                    r_lens.append(rl)
                with torch.no_grad():
                    a_cat = anchor_model.lm_head(torch.cat(ah_sl, dim=0))
                del ah, ah_sl
                s_cat = model.lm_head(torch.cat(sh_sl, dim=0))
                tg_cat = torch.cat(tg_sl, dim=0)
                l_ce = F.cross_entropy(s_cat.float(), tg_cat)
                l_kl = forward_kl_loss(s_cat, a_cat, temperature=args.distill_temp)
                w = float(sum(r_lens)) / float(total_tok)
                _add_bb(w * (0.65 * l_ce + 0.35 * l_kl))
                hist["anc"].append(float(l_ce.item()))
                if args.lambda_mtp_anchor > 0.0:
                    ml, mv = _run_mtp_on_subset(
                        mtp, model, sel_h, embeds, att, batch, idx_anc,
                        list(torch.split(s_cat.detach(), r_lens, dim=0)), args.device, temperature=1.0,
                    )
                    if ml is not None:
                        _add_mtp((w * args.lambda_mtp_anchor) * ml)
                        hist["mtp"].append(mv)
                del a_cat, s_cat, tg_cat, sh_sl

            # 4. CE_ONLY: Pure sharp supervision on clapbacks, anti-pry, summaries & letter counts!
            if idx_ce:
                sh_sl, tg_sl, r_lens = [], [], []
                for b in idx_ce:
                    pl, rl = len(batch[b][0]), len(batch[b][1])
                    sh_sl.append(s_post_h[b, pl - 1 : pl - 1 + rl, :])
                    tg_sl.append(torch.tensor(batch[b][1], dtype=torch.long, device=args.device))
                    r_lens.append(rl)
                s_cat = model.lm_head(torch.cat(sh_sl, dim=0))
                tg_cat = torch.cat(tg_sl, dim=0)
                l_ce = F.cross_entropy(s_cat.float(), tg_cat)
                w = float(sum(r_lens)) / float(total_tok)
                _add_bb(w * l_ce)
                hist["ce_only"].append(float(l_ce.item()))
                if args.lambda_mtp_anchor > 0.0:
                    ml, mv = _run_mtp_on_subset(
                        mtp, model, sel_h, embeds, att, batch, idx_ce,
                        list(torch.split(s_cat.detach(), r_lens, dim=0)), args.device, temperature=1.0,
                    )
                    if ml is not None:
                        _add_mtp((w * args.lambda_mtp_anchor) * ml)
                        hist["mtp"].append(mv)
                del s_cat, tg_cat, sh_sl

            if bb_loss is None:
                continue
            loss = bb_loss + mtp_loss if mtp_loss is not None else bb_loss
            win = min(ga, micro_per_ep - (m_idx // ga) * ga)
            (loss / float(win)).backward()
            if ((m_idx + 1) % ga == 0) or (m_idx + 1 == micro_per_ep):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if ((m_idx + 1) % 200 == 0) or (m_idx + 1 == micro_per_ep):
                print(
                    f"  S5.1a ep{ep+1} {m_idx+1}/{micro_per_ep}: "
                    f"poke={np.mean(hist['poke'][-100:]) if hist['poke'] else 0.0:.3f} "
                    f"fact={np.mean(hist['fact'][-100:]) if hist['fact'] else 0.0:.3f} "
                    f"anc={np.mean(hist['anc'][-100:]) if hist['anc'] else 0.0:.3f} "
                    f"ce_only={np.mean(hist['ce_only'][-100:]) if hist['ce_only'] else 0.0:.3f} "
                    f"mtp={np.mean(hist['mtp'][-100:]) if hist['mtp'] else 0.0:.3f}",
                    flush=True,
                )

    del teacher_9b, anchor_model, opt, sched
    cleanup_gpu()

    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    v3_r, pk_r = _eval_dual_v5_1(
        model, tok, eval_v3_rows, eval_poke_rows,
        label="S5_1a_Poke9B_W4A5", use_fsm=True, batch_size=args.eval_batch_size, device=args.device,
    )
    rep = _load_report_v5_1(work_dir)
    rep["teacher"] = t_info
    rep["stages"]["S5_1a_Poke9B_W4A5"] = v3_r
    rep["poke_stages"]["S5_1a_Poke9B_W4A5"] = pk_r
    _save_report_v5_1(work_dir, rep)

    save_clean_qwen35_v4(model, mtp, out_dir, src_dir=start_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v5_1_report.json", work_dir, backup_dir)
    del model, mtp
    cleanup_gpu()
    return out_dir


# ---------------------------------------------------------------------------
# Stage 5.3: Frozen-Backbone 9B-Guided MTP-1 W4A5 Alignment
# ---------------------------------------------------------------------------

def run_stage5_3_v5_1(args: argparse.Namespace, work_dir: Path, start_dir: Path) -> Path:
    import torch
    import torch.nn.functional as F

    sel_dir = work_dir / "stage5_1a_poke_distill"
    if not _is_valid_v4_ckpt(sel_dir):
        sel_dir = start_dir
    out_dir = work_dir / "stage5_3_mtp_align"

    train_name = "train_v5_1_offline.jsonl" if args.offline_data else "train_v5_1.jsonl"
    train_rows = load_jsonl(Path(args.data_dir) / train_name)
    random.Random(args.seed + 53).shuffle(train_rows)
    if args.mtp_align_rows > 0:
        train_rows = train_rows[: args.mtp_align_rows]

    print(f"\n=== STAGE 5.3 (v5.1): Frozen-Backbone 9B+Student MTP-1 W4A5 Alignment (src={sel_dir.name}, n={len(train_rows)}) ===", flush=True)
    keep_ids = _load_keep_ids(sel_dir)
    backbone, tok, mtp = load_pruned_qwen35_v4(sel_dir, device=args.device, dtype="bfloat16")
    assert mtp is not None
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    bb_norm_before = float(backbone.model.norm.weight.float().norm().item())
    bb_emb_before = float(backbone.model.embed_tokens.weight.float().norm().item())

    teacher_9b, _ = load_sliced_qwen35_teacher(args.teacher_model, keep_ids, device=args.device, dtype="bfloat16")
    apply_qwen35_fake_quant_v4(backbone, head_mode="q4_0", act_mode="q5")
    apply_mtp_fake_quant_v4(mtp, act_mode="q5")
    mtp.train()

    examples = _tokenize_sft_rows_v5_1(tok, train_rows, max_len=args.max_seq_len, build_teacher_prefix=True)
    batches = _make_length_bucketed_batches(examples, max(1, args.distill_batch_size))
    total_steps = len(batches)
    opt = torch.optim.AdamW(mtp.parameters(), lr=args.mtp_align_lr, weight_decay=0.01, betas=(0.9, 0.95))
    warm = max(10, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))
    )

    kl9_hist, kls_hist, ce_hist = [], [], []
    for step_i, batch in enumerate(batches):
        max_l = max(len(p) + len(r) for p, r, _, _ in batch)
        if max_l < 3:
            continue
        inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=args.device)
        att = torch.zeros((len(batch), max_l), dtype=torch.long, device=args.device)
        for b, (p_ids, r_ids, _, _) in enumerate(batch):
            seq = p_ids + r_ids
            inp[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=args.device)
            att[b, : len(seq)] = 1

        idx_poke = [b for b, (p, r, m, tp) in enumerate(batch) if m == "poke_9b" and len(p) >= 1 and len(r) >= 1 and tp]
        idx_fact = [b for b, (p, r, m, _) in enumerate(batch) if m == "factual_9b" and len(p) >= 1 and len(r) >= 1]
        idx_loc = [b for b, (p, r, m, _) in enumerate(batch) if m in ("anchor_only", "ce_only") and len(p) >= 1 and len(r) >= 1]
        if not (idx_poke or idx_fact or idx_loc):
            continue

        with torch.no_grad():
            sel_h, b_post_h, embeds = _backbone_hiddens_no_lm_head(backbone, inp, att, hidden_source=mtp.hidden_source)
        m_h = mtp(sel_h[:, :-2, :], embeds[:, 1:-1, :], attention_mask=att[:, 1:-1], lm_head=None)["hidden_states"]

        loss_parts: List[Tuple[int, Any]] = []
        tot_tok = 0

        # Dual-prefix 9B + student-matched for poke_9b, shared-prefix for factual_9b
        for is_poke, subset in ((True, idx_poke), (False, idx_fact)):
            if not subset:
                continue
            if is_poke:
                max_tl = max(len(batch[b][3]) + len(batch[b][1]) for b in subset)  # type: ignore[arg-type]
                t_inp = torch.full((len(subset), max_tl), tok.pad_token_id, dtype=torch.long, device=args.device)
                t_att = torch.zeros((len(subset), max_tl), dtype=torch.long, device=args.device)
                for li, b in enumerate(subset):
                    st = batch[b][3] + batch[b][1]  # type: ignore[operator]
                    t_inp[li, : len(st)] = torch.tensor(st, dtype=torch.long, device=args.device)
                    t_att[li, : len(st)] = 1
                with torch.no_grad():
                    t_h = teacher_9b.model(input_ids=t_inp, attention_mask=t_att, use_cache=False).last_hidden_state
                del t_inp, t_att
            else:
                if_t = torch.tensor(subset, dtype=torch.long, device=args.device)
                max_lf = max(len(batch[b][0]) + len(batch[b][1]) for b in subset)
                with torch.no_grad():
                    t_h = teacher_9b.model(input_ids=inp[if_t, :max_lf], attention_mask=att[if_t, :max_lf], use_cache=False).last_hidden_state

            h_l, s_l, t_l, tg_l = [], [], [], []
            for li, b in enumerate(subset):
                s_pl, rl = len(batch[b][0]), len(batch[b][1])
                t_pl = len(batch[b][3]) if is_poke else s_pl  # type: ignore[arg-type]
                sl = _slice_mtp_indices(s_pl, rl, m_h.shape[1])
                if sl is None:
                    continue
                t0, t1, j0 = sl
                n = t1 - t0
                h_l.append(m_h[b, t0:t1, :])
                s_l.append(b_post_h[b, t0 + 1 : t1 + 1, :])
                t_l.append(t_h[li, t_pl - 1 + j0 : t_pl - 1 + j0 + n, :])
                tg_l.append(torch.tensor(batch[b][1][j0 : j0 + n], dtype=torch.long, device=args.device))
            del t_h
            if h_l:
                with torch.no_grad():
                    s_cat = backbone.lm_head(torch.cat(s_l, dim=0))
                    t_cat = teacher_9b.lm_head(torch.cat(t_l, dim=0))
                m_log = backbone.lm_head(torch.cat(h_l, dim=0))
                tg_cat = torch.cat(tg_l, dim=0)
                l_kl9 = forward_kl_loss(m_log, t_cat, temperature=1.5)
                l_kls = forward_kl_loss(m_log, s_cat, temperature=1.0)
                l_ce = F.cross_entropy(m_log.float(), tg_cat)
                nt = int(tg_cat.numel())
                tot_tok += nt
                loss_parts.append((nt, 0.35 * l_kl9 + 0.35 * l_kls + 0.30 * l_ce))
                kl9_hist.append(float(l_kl9.item()))
                kls_hist.append(float(l_kls.item()))
                ce_hist.append(float(l_ce.item()))
                del s_cat, t_cat, m_log

        if idx_loc:
            h_l, s_l, tg_l = [], [], []
            for b in idx_loc:
                pl, rl = len(batch[b][0]), len(batch[b][1])
                sl = _slice_mtp_indices(pl, rl, m_h.shape[1])
                if sl is None:
                    continue
                t0, t1, j0 = sl
                n = t1 - t0
                h_l.append(m_h[b, t0:t1, :])
                s_l.append(b_post_h[b, t0 + 1 : t1 + 1, :])
                tg_l.append(torch.tensor(batch[b][1][j0 : j0 + n], dtype=torch.long, device=args.device))
            if h_l:
                with torch.no_grad():
                    s_cat = backbone.lm_head(torch.cat(s_l, dim=0))
                m_log = backbone.lm_head(torch.cat(h_l, dim=0))
                tg_cat = torch.cat(tg_l, dim=0)
                ml, mm = compute_mtp_loss(m_log, s_cat, tg_cat, kl_weight=0.5, ce_weight=0.5, temperature=1.0)
                nt = int(tg_cat.numel())
                tot_tok += nt
                loss_parts.append((nt, ml))
                kls_hist.append(mm["mtp_kl"])
                ce_hist.append(mm["mtp_ce"])
                del s_cat, m_log

        if not loss_parts or tot_tok == 0:
            continue
        loss = sum((float(nt) / float(tot_tok)) * lp for nt, lp in loss_parts)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step_i + 1) % 100 == 0 or (step_i + 1) == total_steps:
            print(
                f"  S5.3 MTP align {step_i+1}/{total_steps}: "
                f"kl9b={np.mean(kl9_hist[-100:]) if kl9_hist else 0.0:.4f} "
                f"kls={np.mean(kls_hist[-100:]) if kls_hist else 0.0:.4f} "
                f"ce={np.mean(ce_hist[-100:]) if ce_hist else 0.0:.4f}",
                flush=True,
            )

    bb_norm_after = float(backbone.model.norm.weight.float().norm().item())
    bb_emb_after = float(backbone.model.embed_tokens.weight.float().norm().item())
    assert bb_norm_before == bb_norm_after and bb_emb_before == bb_emb_after, (
        "Backbone mutated during S5.3 MTP alignment!"
    )
    rep = _load_report_v5_1(work_dir)
    rep["mtp"]["s5_3_align"] = {
        "source_dir": sel_dir.name,
        "rows": len(examples),
        "final_kl_9b": round(float(np.mean(kl9_hist[-100:])) if kl9_hist else 0.0, 4),
        "final_kl_student": round(float(np.mean(kls_hist[-100:])) if kls_hist else 0.0, 4),
        "final_ce": round(float(np.mean(ce_hist[-100:])) if ce_hist else 0.0, 4),
        "backbone_frozen_verified": True,
    }
    _save_report_v5_1(work_dir, rep)
    save_clean_qwen35_v4(backbone, mtp, out_dir, src_dir=sel_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(out_dir, work_dir, backup_dir)
    mirror_to_backup(work_dir / "eval_v5_1_report.json", work_dir, backup_dir)
    del backbone, mtp, teacher_9b, opt, sched
    cleanup_gpu()
    return out_dir


# ---------------------------------------------------------------------------
# Stage 5.4: Final W4A5 & W4A8 FSM Dual Eval + MTP-1 Acceptance + BSCT v4 Export
# ---------------------------------------------------------------------------

def export_pruned_model_to_bsct_v5_1(
    model_dir: Path,
    out_path: Path,
    *,
    head_quant: int,
    dn_state_fp16: bool,
    include_mtp1: bool,
    act_quant_default: int = BSCT_ACT_Q5,
    max_seq_len: int = 2048,
) -> Dict[str, Any]:
    import torch

    keep_meta = json.loads((model_dir / "keep_ids.json").read_text(encoding="utf-8"))
    keep_ids = keep_meta["keep_ids"]
    src_tok_json = json.loads((model_dir / "source_tokenizer.json").read_text(encoding="utf-8"))
    vocab_table, sp_map = build_vocab_table_from_keep(src_tok_json, keep_ids)

    model, _, mtp = load_pruned_qwen35_v4(model_dir, device="cpu", dtype="fp32")
    cfg_raw = model.config
    layer_types = list(cfg_raw.layer_types)
    rp = getattr(cfg_raw, "rope_parameters", None) or {}
    hd = int(cfg_raw.head_dim)
    rot_dim = int(round(hd * float(rp.get("partial_rotary_factor", getattr(cfg_raw, "partial_rotary_factor", 0.25)))))
    rope_theta = float(rp.get("rope_theta", getattr(cfg_raw, "rope_theta", 10_000_000.0)))
    cfg = {
        "vocab_size": len(keep_ids),
        "hidden_size": int(cfg_raw.hidden_size),
        "intermediate_size": int(cfg_raw.intermediate_size),
        "num_layers": int(cfg_raw.num_hidden_layers),
        "num_attention_heads": int(cfg_raw.num_attention_heads),
        "num_key_value_heads": int(cfg_raw.num_key_value_heads),
        "head_dim": hd,
        "max_seq_len": int(max_seq_len),
        "rms_norm_eps": float(cfg_raw.rms_norm_eps),
        "rope_theta": rope_theta,
        "rotary_dim": rot_dim,
        "full_attn_interval": int(getattr(cfg_raw, "full_attention_interval", 4)),
        "linear_num_key_heads": int(cfg_raw.linear_num_key_heads),
        "linear_num_value_heads": int(cfg_raw.linear_num_value_heads),
        "linear_key_head_dim": int(cfg_raw.linear_key_head_dim),
        "linear_value_head_dim": int(cfg_raw.linear_value_head_dim),
        "linear_conv_kernel_dim": int(cfg_raw.linear_conv_kernel_dim),
    }

    with torch.no_grad():
        emb = model.model.embed_tokens.weight.detach().float().cpu().numpy()
        final_norm = 1.0 + model.model.norm.weight.detach().float().cpu().numpy()
        layers: List[Dict[str, Any]] = []
        for l, ltype in enumerate(layer_types):
            lm = model.model.layers[l]
            ly: Dict[str, Any] = {
                "type": ltype,
                "input_layernorm": 1.0 + lm.input_layernorm.weight.detach().float().cpu().numpy(),
                "post_attention_layernorm": 1.0 + lm.post_attention_layernorm.weight.detach().float().cpu().numpy(),
                "gate_proj": lm.mlp.gate_proj.weight.detach().float().cpu().numpy(),
                "up_proj": lm.mlp.up_proj.weight.detach().float().cpu().numpy(),
                "down_proj": lm.mlp.down_proj.weight.detach().float().cpu().numpy(),
            }
            if ltype == "full_attention":
                sa = lm.self_attn
                ly["q_norm"] = 1.0 + sa.q_norm.weight.detach().float().cpu().numpy()
                ly["k_norm"] = 1.0 + sa.k_norm.weight.detach().float().cpu().numpy()
                ly["q_proj"] = sa.q_proj.weight.detach().float().cpu().numpy()
                ly["k_proj"] = sa.k_proj.weight.detach().float().cpu().numpy()
                ly["v_proj"] = sa.v_proj.weight.detach().float().cpu().numpy()
                ly["o_proj"] = sa.o_proj.weight.detach().float().cpu().numpy()
            else:
                la = lm.linear_attn
                conv = la.conv1d.weight.detach().float().cpu().numpy()
                ly["in_proj_qkv"] = la.in_proj_qkv.weight.detach().float().cpu().numpy()
                ly["in_proj_z"] = la.in_proj_z.weight.detach().float().cpu().numpy()
                ly["in_proj_a"] = la.in_proj_a.weight.detach().float().cpu().numpy()
                ly["in_proj_b"] = la.in_proj_b.weight.detach().float().cpu().numpy()
                ly["conv1d"] = conv.reshape(conv.shape[0], conv.shape[-1])
                ly["dt_bias"] = la.dt_bias.detach().float().cpu().numpy()
                ly["A_log"] = la.A_log.detach().float().cpu().numpy()
                ly["dn_norm"] = la.norm.weight.detach().float().cpu().numpy()
                ly["out_proj"] = la.out_proj.weight.detach().float().cpu().numpy()
            layers.append(ly)
        mtp_export = mtp.to_export_dict() if (include_mtp1 and mtp is not None) else None

    del model, mtp
    cleanup_gpu()
    mname = make_bsct_model_name_v5_1(head_quant, include_mtp1)
    total = write_bsct_v4_file(
        out_path,
        model_name=mname,
        vocab_table=vocab_table,
        special_ids=sp_map,
        cfg=cfg,
        embed_tokens=emb,
        layers=layers,
        final_norm_folded=final_norm,
        mtp_head=mtp_export,
        body_quant=BSCT_QUANT_Q4_0_TILE,
        lm_head_quant=head_quant,
        kv_quant=BSCT_KV_Q8_0,
        act_quant_default=act_quant_default,
        dn_state_fp16=dn_state_fp16,
    )
    return {
        "file": out_path.name,
        "model_name": mname,
        "version": BSCT_VERSION_V4 if mtp_export is not None else BSCT_VERSION_V3,
        "bytes": total,
        "mib": round(total / (1024.0 * 1024.0), 2),
        "head_quant": "Q8_0_ROW" if head_quant == BSCT_QUANT_Q8_0_ROW else "Q4_0_TILE",
        "has_mtp1": mtp_export is not None,
        "act_quant_default": "q5" if act_quant_default == BSCT_ACT_Q5 else "q8",
        "dn_state_fp16": dn_state_fp16,
    }


def run_stage5_4_v5_1(
    args: argparse.Namespace,
    work_dir: Path,
    start_dir: Path,
    eval_v3_rows: Sequence[Mapping[str, Any]],
    eval_poke_rows: Sequence[Mapping[str, Any]],
) -> None:
    print("\n=== STAGE 5.4 (v5.1): Final FSM Dual Eval + Live MTP-1 Acceptance + BSCT v4 Export ===", flush=True)
    rep = _load_report_v5_1(work_dir)
    sel_dir = work_dir / "stage5_3_mtp_align"
    if not _is_valid_v4_ckpt(sel_dir):
        sel_dir = work_dir / "stage5_1a_poke_distill"
    if not _is_valid_v4_ckpt(sel_dir):
        sel_dir = start_dir
    print(f"  [selected] {sel_dir}", flush=True)

    model, tok, mtp = load_pruned_qwen35_v4(sel_dir, device=args.device, dtype="bfloat16")
    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
    v3_a5, pk_a5 = _eval_dual_v5_1(
        model, tok, eval_v3_rows, eval_poke_rows,
        label="S5_4_Final_W4A5_FSM", use_fsm=True, batch_size=args.eval_batch_size, device=args.device,
    )
    rep["stages"]["S5_4_Final_W4A5_FSM"] = v3_a5
    rep["poke_stages"]["S5_4_Final_W4A5_FSM"] = pk_a5

    apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q8")
    v3_a8, pk_a8 = _eval_dual_v5_1(
        model, tok, eval_v3_rows, eval_poke_rows,
        label="S5_4_Final_W4A8_FSM", use_fsm=True, batch_size=args.eval_batch_size, device=args.device,
    )
    rep["stages"]["S5_4_Final_W4A8_FSM"] = v3_a8
    rep["poke_stages"]["S5_4_Final_W4A8_FSM"] = pk_a8

    if mtp is not None:
        apply_qwen35_fake_quant_v4(model, head_mode="q4_0", act_mode="q5")
        apply_mtp_fake_quant_v4(mtp, act_mode="q5")
        acc = measure_mtp_acceptance(
            model, mtp, tok, eval_v3_rows,
            lambda r: render_v5_1_prompt(r["messages"], date_iso=r["date_iso"], day_of_week=r["day_of_week"], thinking_mode="open", compact_tool_response=True),
            n_draft=3, max_new_tokens=48, temperatures=(0.0, 0.25), max_prompts=args.mtp_eval_prompts, device=args.device,
        )
        rep["mtp"]["acceptance_w4a5"] = acc
        print(f"  [MTP-1 acceptance W4A5] {json.dumps(acc['temperatures'])}", flush=True)

    del model, mtp
    cleanup_gpu()

    export_dir = work_dir / "release_v5_1"
    export_dir.mkdir(parents=True, exist_ok=True)
    specs = (
        (PRIMARY_BSCT_NAME, BSCT_QUANT_Q4_0_TILE, True, True, BSCT_ACT_Q5),
        (HEADQ8_BSCT_NAME, BSCT_QUANT_Q8_0_ROW, True, True, BSCT_ACT_Q5),
        (V3COMPAT_BSCT_NAME, BSCT_QUANT_Q4_0_TILE, True, False, BSCT_ACT_Q5),
    )
    artifacts: Dict[str, Any] = {}
    for fname, hq, fp16dn, inc_mtp, aq in specs:
        info = export_pruned_model_to_bsct_v5_1(
            sel_dir, export_dir / fname,
            head_quant=hq, dn_state_fp16=fp16dn, include_mtp1=inc_mtp,
            act_quant_default=aq, max_seq_len=args.export_max_seq_len,
        )
        artifacts[fname] = info
        print(f"  [export] {fname} -> v{info['version']} {info['mib']:.2f} MiB (mtp1={info['has_mtp1']})", flush=True)

    shutil.copy2(sel_dir / "keep_ids.json", export_dir / "keep_ids.json")
    if (sel_dir / "mtp_config.json").exists():
        shutil.copy2(sel_dir / "mtp_config.json", export_dir / "mtp_config.json")
    (export_dir / "poke_prefix_sha256.txt").write_text(
        f"est_tokens={poke_prefix_token_count()}\nsha256_2026_12_30={compute_poke_prefix_sha256('2026-12-30')}\n",
        encoding="utf-8",
    )
    if "acceptance_w4a5" in rep["mtp"]:
        (export_dir / "mtp_acceptance.json").write_text(json.dumps(rep["mtp"]["acceptance_w4a5"], indent=2), encoding="utf-8")

    rep["exports"] = {"selected_checkpoint": str(sel_dir), "artifacts": artifacts}
    rep["generated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    _save_report_v5_1(work_dir, rep)
    shutil.copy2(work_dir / "eval_v5_1_report.json", export_dir / "eval_v5_1_report.json")
    (export_dir / "eval_poke_30_report.json").write_text(json.dumps(rep["poke_stages"], indent=2), encoding="utf-8")

    md = (
        "# Project Biscuit v5.1 (`Edgy Poke + Rich Assistant` — `Qwen3.5-9B` -> `532M`, `W4A5` + `MTP-1`) Report\n\n"
        "## `eval_v3_100` Holdout\n\n"
        + compare_eval_v3_stages(rep["stages"])
        + "\n"
        + format_eval_poke_md(pk_a5)
    )
    if "acceptance_w4a5" in rep["mtp"]:
        md += "\n## MTP-1 Speculative Acceptance (`W4A5`, 3-step draft)\n\n"
        for tk, tv in rep["mtp"]["acceptance_w4a5"]["temperatures"].items():
            md += f"- `{tk}`: **{tv['mean_accepted_per_verify']:.3f}** tok/verify (`{tv['per_step_acceptance']}`)\n"
    (export_dir / "eval_v5_1_report.md").write_text(md, encoding="utf-8")
    (work_dir / "eval_v5_1_report.md").write_text(md, encoding="utf-8")
    (export_dir / "eval_poke_30_report.md").write_text(format_eval_poke_md(pk_a5), encoding="utf-8")

    tar_path = work_dir / "biscuit_v5_1_primary.tar"
    with tarfile.open(tar_path, "w") as tf:
        for fn in (
            PRIMARY_BSCT_NAME,
            V3COMPAT_BSCT_NAME,
            "keep_ids.json",
            "mtp_config.json",
            "mtp_acceptance.json",
            "poke_prefix_sha256.txt",
            "eval_v5_1_report.json",
            "eval_v5_1_report.md",
            "eval_poke_30_report.json",
            "eval_poke_30_report.md",
        ):
            fp = export_dir / fn
            if fp.exists():
                tf.add(fp, arcname=fn)
    print("\n" + md, flush=True)
    print(f"  [bundle] {tar_path} ({tar_path.stat().st_size / (1024*1024):.1f} MiB)", flush=True)

    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    mirror_to_backup(export_dir, work_dir, backup_dir)
    mirror_to_backup(tar_path, work_dir, backup_dir)

    if args.colab_download:
        try:
            from google.colab import files  # type: ignore

            files.download(str(tar_path))
        except Exception as exc:
            print(f"  [colab-download skipped] {exc}", flush=True)


# ---------------------------------------------------------------------------
# CLI & Auto-Sizing Orchestrator
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Project Biscuit v5.1 (Edgy Poke + Rich Assistant) A100 pipeline.")
    p.add_argument("--stage", default="all", choices=["all", "0", "5.0", "5.1a", "5.3", "5.4"])
    p.add_argument("--base-mode", default="fresh", choices=["fresh", "warm"])
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--init-checkpoint", default="", help="Existing BF16 checkpoint for --base-mode warm")
    p.add_argument("--keep-ids", default="", help="Optional exact keep_ids.json (else reproduces v4 prune)")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--multilingual-reserve", type=int, default=4096)
    p.add_argument("--teacher-model", default=DEFAULT_TEACHER_REPO)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--data-dir", default=str(V5_1_DATA_DIR))
    p.add_argument("--eval-v3-path", default=str(DEFAULT_EVAL_V3_PATH))
    p.add_argument("--eval-poke-path", default=str(DEFAULT_EVAL_POKE_PATH))
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--export-max-seq-len", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    p.add_argument("--allow-non-a100", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=20261232)
    p.add_argument("--offline-data", action="store_true")
    # Stage 5.0 BF16 warmup (fresh mode)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--warmup-lr", type=float, default=3.5e-5)
    p.add_argument("--warmup-batch-size", type=int, default=12)
    p.add_argument("--warmup-grad-accum", type=int, default=2)
    p.add_argument("--skip-warmup-eval", action="store_true", default=False)
    # Stage 5.1a 4-way Persona-Conditioned 9B Distillation
    p.add_argument("--distill-epochs", type=int, default=1)
    p.add_argument("--distill-lr", type=float, default=1.5e-5)
    p.add_argument("--distill-batch-size", type=int, default=8)
    p.add_argument("--distill-grad-accum", type=int, default=3)
    p.add_argument("--jsd-beta", type=float, default=0.5)
    p.add_argument("--distill-temp", type=float, default=1.5)
    p.add_argument("--lambda-mtp-9b", type=float, default=0.30)
    p.add_argument("--lambda-mtp-anchor", type=float, default=0.25)
    # Stage 5.3 & 5.4
    p.add_argument("--mtp-align-rows", type=int, default=4800)
    p.add_argument("--mtp-align-lr", type=float, default=3e-5)
    p.add_argument("--mtp-eval-prompts", type=int, default=40)
    p.add_argument("--eval-batch-size", type=int, default=24)
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
    p.add_argument("--backup-dir", default="")
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--colab-download", action="store_true", default=False)
    return p


def auto_size_v5_1(args: argparse.Namespace) -> None:
    if not str(args.device).startswith("cuda"):
        return
    vram = get_vram_gib()
    if vram >= 70.0:
        args.distill_batch_size = min(args.distill_batch_size, 8)
        args.distill_grad_accum = max(args.distill_grad_accum, 3)
        args.warmup_batch_size = min(args.warmup_batch_size, 12)
        args.warmup_grad_accum = max(args.warmup_grad_accum, 2)
        args.grad_checkpointing = True
    elif vram >= 35.0:
        args.distill_batch_size = min(args.distill_batch_size, 4)
        args.distill_grad_accum = max(args.distill_grad_accum, 6)
        args.warmup_batch_size = min(args.warmup_batch_size, 6)
        args.warmup_grad_accum = max(args.warmup_grad_accum, 4)
        args.grad_checkpointing = True
    print(
        f"  [auto-size v5.1] VRAM={vram:.1f} GiB | distill={args.distill_batch_size}x{args.distill_grad_accum} "
        f"| warmup={args.warmup_batch_size}x{args.warmup_grad_accum} | gc={args.grad_checkpointing}",
        flush=True,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    gpu_info = assert_a100_gpu(args.device, allow_non_a100=args.allow_non_a100)
    print(f"  [gpu-gate v5.1] {gpu_info}", flush=True)
    if str(args.device).startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
    auto_size_v5_1(args)
    set_seed(args.seed)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    eval_v3_rows = load_eval_v3_100(Path(args.eval_v3_path))
    eval_poke_rows = load_eval_poke_30(Path(args.eval_poke_path))

    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    if args.resume and backup_dir is not None:
        for rel in (
            "eval_v5_1_report.json",
            "eval_v5_1_report.md",
            "stage0_pruned",
            "stage5_0_warmup",
            "stage5_1a_poke_distill",
            "stage5_3_mtp_align",
            "release_v5_1",
            "biscuit_v5_1_primary.tar",
        ):
            restore_from_backup(rel, work_dir, backup_dir)

    if args.base_mode == "warm":
        if not args.init_checkpoint or not _is_valid_v4_ckpt(Path(args.init_checkpoint)):
            raise FileNotFoundError(f"--base-mode warm requires valid --init-checkpoint (got {args.init_checkpoint!r})")
        start_dir = Path(args.init_checkpoint)
        default_stages = ["5.1a", "5.3", "5.4"]
    else:
        start_dir = work_dir / "stage0_pruned"
        default_stages = ["0", "5.0", "5.1a", "5.3", "5.4"]

    stages = default_stages if args.stage == "all" else [args.stage]
    ckpt_markers = {
        "0": work_dir / "stage0_pruned" / "mtp_head.pt",
        "5.0": work_dir / "stage5_0_warmup" / "mtp_head.pt",
        "5.1a": work_dir / "stage5_1a_poke_distill" / "mtp_head.pt",
        "5.3": work_dir / "stage5_3_mtp_align" / "mtp_head.pt",
        "5.4": work_dir / "biscuit_v5_1_primary.tar",
    }

    active_dir = start_dir
    for st in stages:
        if args.resume and ckpt_markers[st].exists():
            print(f"STAGE_V5_1_SKIP:{st} (exists: {ckpt_markers[st]})", flush=True)
            if st in ("0", "5.0"):
                active_dir = ckpt_markers[st].parent
            continue
        t0 = time.time()
        if st == "0":
            active_dir = run_stage0_v5_1(args, work_dir)
        elif st == "5.0":
            src = work_dir / "stage0_pruned" if _is_valid_v4_ckpt(work_dir / "stage0_pruned") else active_dir
            active_dir = run_stage5_0_warmup(args, work_dir, src, eval_v3_rows, eval_poke_rows)
        elif st == "5.1a":
            src = work_dir / "stage5_0_warmup" if (args.base_mode == "fresh" and _is_valid_v4_ckpt(work_dir / "stage5_0_warmup")) else active_dir
            run_stage5_1a_v5_1(args, work_dir, src, eval_v3_rows, eval_poke_rows)
        elif st == "5.3":
            run_stage5_3_v5_1(args, work_dir, active_dir)
        elif st == "5.4":
            run_stage5_4_v5_1(args, work_dir, active_dir, eval_v3_rows, eval_poke_rows)
        cleanup_gpu()
        print(f"STAGE_V5_1_DONE:{st} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
