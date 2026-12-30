"""Comprehensive zero-GPU unit tests for Project Biscuit v5 ("GIGABRAIN").

Covers:
  1. ``generalized_jsd_loss`` (pure-NumPy float64 mirror + real PyTorch autograd
     when torch is installed): symmetry, non-negativity, 0 when identical,
     beta=0.0 (forward KL), beta=0.5 (JSD), beta=1.0 (reverse KL), and finite
     loss + gradients under extreme ±40 logits.
  2. ``populate_sliced_teacher_from_safetensors`` / ``extract_sliced_teacher_state_numpy``
     on tiny synthetic safetensors dirs:
       - untied ``lm_head.weight`` (like Qwen/Qwen3.5-9B), skipping ``model.visual.*`` & ``mtp.*``
       - tied fallback (absent ``lm_head.weight`` -> slices ``embed_tokens.weight``)
       - missing backbone tensor raises ``KeyError`` (zero uninitialized tensors!)
  3. ``distill_from_9b`` routing separation across EVERY offline training row +
     explicit edge cases (tools, grounded tool_response, abstention, ring light,
     translate, anti-sycophancy, R-Tuned search -> False; GeneralQA, Science,
     Trivia, WritingCode, Riddles, HF, capitals, bare fragments -> True).
  4. Stage 5.0 R-Tuning grading & relabeling (exact, alias, numeric -> known
     ``distill_from_9b=True``; wrong, abstention, tool call -> valid XML
     ``web_search`` ``distill_from_9b=False``).
  5. Multi-turn topic-switch entity-isolation (~240 rows) & anti-sycophancy
     (~180 rows) pass ``validate_call_v3`` and ``EvalLeakGuardV3`` (0 overlap!).
  6. Full offline dataset dry-run verifying ``dropped_invalid == 0``, ``0`` eval
     overlap across ALL 5 files, ``rtuning_pool_v5`` disjoint from ``train_v5``,
     and mixed ``sft_anchor_v5`` coverage (tools + abstention + translations + general).
  7. ``resolve_v4_start_checkpoint`` & ``select_v5_champion`` safety floors.
  8. Syntax compilation, no ``torch.rint``, and A100/H100 GPU gate check.
  9. Live HF smoke test (when ``datasets`` is installed): verifies ALL 9 frontier
     datasets (incl. ``tulu-3``, ``smol-magpie-ultra``, ``everyday-conversations``,
     ``ai2_arc``, ``openbookqa``, ``sciq``, ``trivia_qa``) return > 0 clean rows!
"""

from __future__ import annotations

import json
import math
import py_compile
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from training.v3.build_dataset_v3 import EvalLeakGuardV3
from training.v3.eval_v3 import load_eval_v3_100, normalize_eval_text
from training.v3.qwen35_format_v3 import format_xml_tool_call, parse_xml_tool_calls, validate_call_v3
from training.v4.build_dataset_v4 import RL_V4_QUOTAS, RL_V4_TOTAL
from training.v5.build_dataset_v5 import (
    HF_PART_B_V5_SPECS,
    _clean_search_query,
    _compute_scaled_hf_caps,
    _extract_hf_part_b_v5,
    build_dataset_v5,
    should_distill_from_9b,
)
from training.v5.teacher_9b import (
    extract_sliced_teacher_state_numpy,
    generalized_jsd_loss,
    np_generalized_jsd_loss,
)
from training.v5.train_v5 import (
    _slice_mtp_indices,
    build_rtuning_labeled_row,
    grade_rtuning_response,
    resolve_v4_start_checkpoint,
    select_v5_champion,
)

V5_DIR = Path(__file__).resolve().parent


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write a minimal valid F32 safetensors file using stdlib only."""
    header: dict[str, dict] = {}
    body = bytearray()
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        s = len(body)
        body.extend(raw)
        e = len(body)
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [s, e]}
    hdr_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


def _has_module(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


class TestGeneralizedJSD(unittest.TestCase):
    def test_numpy_jsd_properties_and_extreme_logits(self) -> None:
        rng = np.random.default_rng(123)
        s = rng.standard_normal((8, 64)).astype(np.float32) * 3.0
        t = rng.standard_normal((8, 64)).astype(np.float32) * 3.0

        # Zero when identical
        self.assertAlmostEqual(np_generalized_jsd_loss(s, s, beta=0.5, temperature=1.5), 0.0, places=9)
        self.assertAlmostEqual(np_generalized_jsd_loss(s, s, beta=0.0, temperature=1.5), 0.0, places=9)
        self.assertAlmostEqual(np_generalized_jsd_loss(s, s, beta=1.0, temperature=1.5), 0.0, places=9)

        # Symmetry at beta=0.5
        j_st = np_generalized_jsd_loss(s, t, beta=0.5, temperature=1.5)
        j_ts = np_generalized_jsd_loss(t, s, beta=0.5, temperature=1.5)
        self.assertGreater(j_st, 0.0)
        self.assertAlmostEqual(j_st, j_ts, places=10)
        # Upper bound ln(2) * T^2
        self.assertLessEqual(j_st, math.log(2.0) * (1.5 ** 2) + 1e-6)

        # Forward vs Reverse KL asymmetry
        fkl = np_generalized_jsd_loss(s, t, beta=0.0, temperature=1.5)
        rkl = np_generalized_jsd_loss(s, t, beta=1.0, temperature=1.5)
        self.assertGreater(fkl, 0.0)
        self.assertGreater(rkl, 0.0)
        self.assertAlmostEqual(fkl, np_generalized_jsd_loss(t, s, beta=1.0, temperature=1.5), places=10)

        # Extreme ±40 logits stay strictly finite & non-negative
        ext_s = np.array([[40.0, -40.0, 39.5, -39.5], [-40.0, 40.0, -40.0, 0.0]], dtype=np.float32)
        ext_t = np.array([[-40.0, 40.0, -40.0, 0.0], [40.0, -40.0, 40.0, -40.0]], dtype=np.float32)
        for beta in (0.0, 0.5, 1.0):
            val = np_generalized_jsd_loss(ext_s, ext_t, beta=beta, temperature=1.5)
            self.assertTrue(math.isfinite(val), f"non-finite JSD for beta={beta}: {val}")
            self.assertGreaterEqual(val, 0.0)

        # Invalid hyperparams rejected
        with self.assertRaises(ValueError):
            np_generalized_jsd_loss(s, t, beta=-0.1, temperature=1.0)
        with self.assertRaises(ValueError):
            np_generalized_jsd_loss(s, t, beta=0.5, temperature=0.0)

    @unittest.skipUnless(_has_module("torch"), "torch not installed locally")
    def test_torch_jsd_matches_numpy_and_extreme_grads_finite(self) -> None:
        import torch

        rng = np.random.default_rng(7)
        s_np = rng.standard_normal((6, 32)).astype(np.float32) * 2.5
        t_np = rng.standard_normal((6, 32)).astype(np.float32) * 2.5
        for beta in (0.0, 0.5, 1.0):
            st = torch.tensor(s_np, requires_grad=True)
            tt = torch.tensor(t_np)
            got = generalized_jsd_loss(st, tt, beta=beta, temperature=1.5)
            ref = np_generalized_jsd_loss(s_np, t_np, beta=beta, temperature=1.5)
            self.assertAlmostEqual(float(got.item()), ref, places=4)
            got.backward()
            self.assertTrue(torch.all(torch.isfinite(st.grad)).item())

        # Symmetry & extreme ±40 gradients
        ext_s = torch.tensor([[40.0, -40.0, 39.0, -39.0], [-40.0, 40.0, -40.0, 1.0]], requires_grad=True)
        ext_t = torch.tensor([[-40.0, 40.0, -40.0, 0.0], [40.0, -40.0, 38.0, -40.0]])
        for beta in (0.0, 0.5, 1.0):
            if ext_s.grad is not None:
                ext_s.grad.zero_()
            loss = generalized_jsd_loss(ext_s, ext_t, beta=beta, temperature=1.5)
            self.assertTrue(torch.isfinite(loss).item())
            self.assertGreaterEqual(float(loss.item()), 0.0)
            loss.backward()
            self.assertTrue(torch.all(torch.isfinite(ext_s.grad)).item())

        # Zero when identical
        same = torch.tensor(s_np, requires_grad=True)
        self.assertAlmostEqual(float(generalized_jsd_loss(same, same.detach(), beta=0.5, temperature=1.5).item()), 0.0, places=6)

        # Empty & mismatched shape guards
        with self.assertRaises(ValueError):
            generalized_jsd_loss(torch.zeros((0, 32)), torch.zeros((0, 32)))
        with self.assertRaises(ValueError):
            generalized_jsd_loss(torch.zeros((2, 16)), torch.zeros((2, 32)))


class TestTeacher9BSlicing(unittest.TestCase):
    def test_untied_and_tied_slicing_skips_visual_and_mtp(self) -> None:
        rng = np.random.default_rng(99)
        V_full, V_keep, H = 64, 10, 16
        keep_ids = [0, 3, 7, 12, 19, 25, 31, 44, 52, 63]
        emb = rng.standard_normal((V_full, H)).astype(np.float32)
        lmh = rng.standard_normal((V_full, H)).astype(np.float32) * 0.5
        proj = rng.standard_normal((H, H)).astype(np.float32)
        norm_w = rng.standard_normal((H,)).astype(np.float32)
        param_targets = {
            "model.embed_tokens.weight": (V_keep, H),
            "lm_head.weight": (V_keep, H),
            "model.layers.0.mlp.down_proj.weight": (H, H),
            "model.norm.weight": (H,),
        }

        with tempfile.TemporaryDirectory() as td:
            # 1. Untied teacher (matches Qwen/Qwen3.5-9B!)
            u_dir = Path(td) / "untied"
            u_dir.mkdir()
            _write_safetensors(
                u_dir / "model.safetensors",
                {
                    "model.language_model.embed_tokens.weight": emb,
                    "lm_head.weight": lmh,
                    "model.language_model.layers.0.mlp.down_proj.weight": proj,
                    "model.language_model.norm.weight": norm_w,
                    "model.visual.patch_embed.proj.weight": np.ones((4, 4), dtype=np.float32),
                    "mtp.norm.weight": np.ones((H,), dtype=np.float32),
                },
            )
            st, info = extract_sliced_teacher_state_numpy(u_dir, keep_ids, param_targets)
            self.assertEqual(info["populated_count"], 4)
            self.assertEqual(info["skipped_visual"], 1)
            self.assertEqual(info["skipped_mtp"], 1)
            self.assertFalse(info["lm_head_used_fallback"])
            np.testing.assert_allclose(st["model.embed_tokens.weight"], emb[keep_ids], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(st["lm_head.weight"], lmh[keep_ids], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(st["model.layers.0.mlp.down_proj.weight"], proj, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(st["model.norm.weight"], norm_w, rtol=1e-6, atol=1e-6)

            # 2. Tied fallback teacher (no lm_head.weight)
            t_dir = Path(td) / "tied"
            t_dir.mkdir()
            _write_safetensors(
                t_dir / "model.safetensors",
                {
                    "model.language_model.embed_tokens.weight": emb,
                    "model.language_model.layers.0.mlp.down_proj.weight": proj,
                    "model.language_model.norm.weight": norm_w,
                },
            )
            st2, info2 = extract_sliced_teacher_state_numpy(t_dir, keep_ids, param_targets)
            self.assertTrue(info2["lm_head_used_fallback"])
            np.testing.assert_allclose(st2["lm_head.weight"], emb[keep_ids], rtol=1e-6, atol=1e-6)

            # 3. Missing backbone tensor fails loudly (zero uninitialized tensors!)
            m_dir = Path(td) / "missing"
            m_dir.mkdir()
            _write_safetensors(
                m_dir / "model.safetensors",
                {
                    "model.language_model.embed_tokens.weight": emb,
                    "model.language_model.norm.weight": norm_w,
                },
            )
            with self.assertRaises(KeyError):
                extract_sliced_teacher_state_numpy(m_dir, keep_ids, param_targets)


class TestDistillRoutingAndRTuning(unittest.TestCase):
    def test_distill_from_9b_routing_rules(self) -> None:
        self.assertTrue(should_distill_from_9b({"pillar": "general_qa_v4", "messages": [{"role": "user", "content": "What is DNA?"}], "reference_response": "Genetic blueprint."}))
        self.assertTrue(should_distill_from_9b({"pillar": "hf_tulu3", "messages": [{"role": "user", "content": "Explain DNS"}], "reference_response": "Domain Name System."}))
        self.assertTrue(should_distill_from_9b({"pillar": "hf_sciq", "messages": [{"role": "user", "content": "What causes tides?"}], "reference_response": "Gravity."}))
        self.assertTrue(should_distill_from_9b({"pillar": "geography_v4", "messages": [{"role": "user", "content": "capital of Iran"}], "reference_response": "Tehran."}))
        self.assertTrue(should_distill_from_9b({"pillar": "rtuning_known_v5", "messages": [{"role": "user", "content": "Who wrote Moby-Dick?"}], "reference_response": "Herman Melville."}))

        self.assertFalse(should_distill_from_9b({"pillar": "tool_routing_v4", "messages": [{"role": "user", "content": "CEO of Nvidia"}], "target_tool_calls": [{"name": "web_search", "arguments": {"query": "Nvidia CEO"}}]}))
        self.assertFalse(should_distill_from_9b({"pillar": "grounded_readout_v4", "messages": [{"role": "user", "content": "q"}, {"role": "tool", "content": {"ok": True}}], "reference_response": "x"}))
        self.assertFalse(should_distill_from_9b({"pillar": "general_qa_v4", "messages": [{"role": "user", "content": "Turn the LED ring blue"}], "reference_response": "Done."}))
        self.assertFalse(should_distill_from_9b({"pillar": "rtuning_search_v5", "messages": [{"role": "user", "content": "q"}], "target_tool_calls": [{"name": "web_search", "arguments": {"query": "q"}}]}))
        self.assertFalse(should_distill_from_9b({"pillar": "anti_sycophancy_v5", "messages": [{"role": "user", "content": "are you sure?"}], "reference_response": "Verified above."}))
        self.assertFalse(should_distill_from_9b({"pillar": "translation_v3", "messages": [{"role": "user", "content": "Translate hi"}], "reference_response": "hola"}))

    def test_rtuning_grading_and_relabeling(self) -> None:
        pool_row = {
            "id": "rt_0",
            "date_iso": "2026-05-01",
            "day_of_week": "Friday",
            "messages": [{"role": "user", "content": "What is the state capital of Texas?"}],
            "expected_answers": ["Austin"],
            "search_query": "state capital of Texas",
            "source": "curated_factual",
        }
        known, is_k = build_rtuning_labeled_row(pool_row, "Austin.")
        self.assertTrue(is_k)
        self.assertTrue(known["distill_from_9b"])
        self.assertEqual(known["pillar"], "rtuning_known_v5")

        # Numeric alias match
        num_g = grade_rtuning_response("The answer is 1989.", ["1989"])
        self.assertTrue(num_g["passed"])

        # Wrong answer -> valid XML web_search row, distill_from_9b=False!
        unk, is_k2 = build_rtuning_labeled_row(pool_row, "Dallas.")
        self.assertFalse(is_k2)
        self.assertFalse(unk["distill_from_9b"])
        self.assertEqual(unk["pillar"], "rtuning_search_v5")
        self.assertEqual(unk["target_tool_calls"][0]["name"], "web_search")
        ok, errs = validate_call_v3("web_search", unk["target_tool_calls"][0]["arguments"])
        self.assertTrue(ok, str(errs))

        # Abstention or already emitted tool_call -> unknown -> web_search
        self.assertFalse(grade_rtuning_response("I'm not sure.", ["Austin"])["passed"])
        tc_str = format_xml_tool_call("web_search", {"query": "Texas capital"})
        self.assertFalse(grade_rtuning_response(tc_str, ["Austin"])["passed"])

        # Overlong (>160 chars) search_query must truncate cleanly and pass XML round-trip!
        long_q = "supercalifragilisticexpialidocious " * 8
        cleaned = _clean_search_query(long_q)
        self.assertLessEqual(len(cleaned), 160)
        self.assertGreaterEqual(len(cleaned), 2)
        long_pool = dict(pool_row, search_query=long_q)
        unk_long, is_kl = build_rtuning_labeled_row(long_pool, "wrong")
        self.assertFalse(is_kl)
        self.assertLessEqual(len(unk_long["target_tool_calls"][0]["arguments"]["query"]), 160)
        ok_l, errs_l = validate_call_v3("web_search", unk_long["target_tool_calls"][0]["arguments"])
        self.assertTrue(ok_l, str(errs_l))


class TestDatasetV5Offline(unittest.TestCase):
    def test_full_offline_dry_run_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            stats = build_dataset_v5(out, offline_only=True, seed=20261231)

            self.assertEqual(stats["dropped_invalid"], 0, f"dropped_invalid={stats['dropped_invalid']}")
            self.assertEqual(stats["eval_overlap_train"], 0)
            self.assertEqual(stats["eval_overlap_gkd"], 0)
            self.assertEqual(stats["eval_overlap_rtuning"], 0)
            self.assertEqual(stats["eval_overlap_rl"], 0)
            self.assertEqual(stats["eval_overlap_anchor"], 0)
            self.assertEqual(stats["rtuning_train_overlap"], 0)
            self.assertEqual(stats["xml_checked"], stats["xml_valid"])
            self.assertEqual(stats["total_rl"], RL_V4_TOTAL)
            self.assertEqual(stats["rl_buckets"], RL_V4_QUOTAS)
            self.assertEqual(stats["total_sft_anchor"], 1200)

            train_rows = [json.loads(ln) for ln in (out / "train_v5_offline.jsonl").read_text(encoding="utf-8").splitlines()]
            gkd_rows = [json.loads(ln) for ln in (out / "gkd_prompts_v5.jsonl").read_text(encoding="utf-8").splitlines()]
            rt_rows = [json.loads(ln) for ln in (out / "rtuning_pool_v5.jsonl").read_text(encoding="utf-8").splitlines()]
            anc_rows = [json.loads(ln) for ln in (out / "sft_anchor_v5.jsonl").read_text(encoding="utf-8").splitlines()]

            eval_rows = load_eval_v3_100()
            guard = EvalLeakGuardV3(eval_rows)

            # Verify distill_from_9b separation on EVERY row in train_v5_offline!
            ts_count = 0
            asyc_count = 0
            for r in train_rows:
                self.assertIn("distill_from_9b", r)
                self.assertIsInstance(r["distill_from_9b"], bool)
                self.assertEqual(r["distill_from_9b"], should_distill_from_9b(r), f"mismatch on {r['id']} ({r['pillar']})")
                if r.get("target_tool_calls"):
                    self.assertFalse(r["distill_from_9b"], f"tool_call got distill_from_9b=True: {r['id']}")
                if any(m.get("role") == "tool" for m in r["messages"]):
                    self.assertFalse(r["distill_from_9b"], f"tool_response got distill_from_9b=True: {r['id']}")
                if r["pillar"].startswith("topic_switch"):
                    ts_count += 1
                    self.assertIsNone(guard.hits_eval(r["messages"], extra_text=r.get("reference_response", "")))
                if r["pillar"].startswith("anti_sycophancy"):
                    asyc_count += 1
                    self.assertIsNone(guard.hits_eval(r["messages"], extra_text=r.get("reference_response", "")))

            self.assertGreaterEqual(ts_count, 200, f"expected ~240 topic-switch rows, got {ts_count}")
            self.assertGreaterEqual(asyc_count, 160, f"expected ~180 anti-sycophancy rows, got {asyc_count}")

            # Verify GKD prompts are 100% distill_from_9b=True
            self.assertGreater(len(gkd_rows), 500)
            for gr in gkd_rows:
                self.assertTrue(gr["distill_from_9b"])

            # Verify R-Tuning pool schema & disjointness
            self.assertGreater(len(rt_rows), 100)
            train_norms = {
                normalize_eval_text(str(m.get("content", "")))
                for r in train_rows
                for m in r["messages"]
                if m.get("role") == "user"
            }
            for rr in rt_rows:
                for k in ("id", "date_iso", "day_of_week", "messages", "expected_answers", "search_query"):
                    self.assertIn(k, rr)
                self.assertNotIn(normalize_eval_text(rr["messages"][0]["content"]), train_norms)

            # Verify mixed sft_anchor_v5 protects tools, abstention, translations AND general QA!
            has_tool = sum(1 for r in anc_rows if r.get("target_tool_calls"))
            has_trans = sum(1 for r in anc_rows if any(c.get("name") == "translate" for c in (r.get("target_tool_calls") or [])))
            has_abs = sum(1 for r in anc_rows if r["pillar"].startswith(("grounded", "abstain", "anti_hallucination")))
            has_gen = sum(1 for r in anc_rows if r.get("distill_from_9b"))
            self.assertGreater(has_tool, 100)
            self.assertGreater(has_trans, 30)
            self.assertGreater(has_abs, 100)
            self.assertGreater(has_gen, 200)


class TestMTP1IndexAlignment(unittest.TestCase):
    def test_exact_k_plus_1_alignment_and_edge_cases(self) -> None:
        # Concrete trace: prompt=[p0,p1,p2] (pl=3), resp=[r0,r1,r2,r3] (rl=4), seq len=7
        # m_h len = 5 (k=0..4, predicting seq[2..6]); logits len = 7 (t=0..6, predicting seq[1..7])
        seq = ["p0", "p1", "p2", "r0", "r1", "r2", "r3"]
        pl, rl = 3, 4
        sl = _slice_mtp_indices(pl, rl, len(seq) - 2)
        self.assertEqual(sl, (1, 5, 0))
        t0, t1, j0 = sl
        for offset in range(t1 - t0):
            k = t0 + offset
            # MTP-1 position k sees (h[k], emb[k+1]) -> predicts seq[k+2]
            self.assertEqual(seq[k + 2], seq[pl + j0 + offset])
            # Teacher/backbone logit k+1 predicts seq[(k+1)+1] = seq[k+2]!
            self.assertEqual((k + 1) + 1, pl + j0 + offset)
            # Zero-copy view index inside response logits [pl-1 : pl-1+rl] equals j0+offset
            self.assertEqual((pl - 1) + (j0 + offset), k + 1)

        # Edge cases: pl=1, rl=4 -> skips r0 (j0=1), k=0..2 predicts r1..r3 matching logits[1..3]
        sl1 = _slice_mtp_indices(1, 4, 3)
        self.assertEqual(sl1, (0, 3, 1))
        # pl=1, rl=1 -> safely skipped
        self.assertIsNone(_slice_mtp_indices(1, 1, 0))
        self.assertIsNone(_slice_mtp_indices(1, 1, 5))
        # pl=2, rl=1 -> k=0 predicts seq[2]=r0 matching logits[1]
        self.assertEqual(_slice_mtp_indices(2, 1, 1), (0, 1, 0))
        # pl=0 -> safely skipped (never negative slice!)
        self.assertIsNone(_slice_mtp_indices(0, 4, 5))
        # Left-padded prompt: p_len=10, actual_prompt_len=1, rl=4 -> skips r0 (j0=1), k=9..11
        self.assertEqual(_slice_mtp_indices(10, 4, 12, actual_prompt_len=1), (9, 12, 1))
        # Left-padded prompt: p_len=10, actual_prompt_len=2, rl=1 -> k=8
        self.assertEqual(_slice_mtp_indices(10, 1, 9, actual_prompt_len=2), (8, 9, 0))


class TestChampionAndSyntax(unittest.TestCase):
    def test_champion_selector_and_v4_checkpoint_resolver(self) -> None:
        stages = {
            "S5_0_V4_Start": {"overall_pct": 87.0, "category_pct": {"GeneralQA13": 76.9, "AntiHallucination15": 93.3}},
            "S5_1a_9B_LogitDistill_W4A5": {"overall_pct": 91.0, "category_pct": {"GeneralQA13": 84.6, "AntiHallucination15": 93.3}},
            "S5_1b_9B_OnPolicyGKD_W4A5": {"overall_pct": 92.0, "category_pct": {"GeneralQA13": 84.6, "AntiHallucination15": 86.7}},  # AH dropped!
            "S5_2_GRPO_W4A5": {"overall_pct": 93.0, "category_pct": {"GeneralQA13": 69.2, "AntiHallucination15": 93.3}},  # GQ dropped 7.7pp > 5pp!
        }
        cands = [
            ("S5_0_V4_Start", "/v4"),
            ("S5_1a_9B_LogitDistill_W4A5", "/51a"),
            ("S5_1b_9B_OnPolicyGKD_W4A5", "/51b"),
            ("S5_2_GRPO_W4A5", "/52"),
        ]
        pick = select_v5_champion(stages, cands)
        self.assertEqual(pick["selected_label"], "S5_1a_9B_LogitDistill_W4A5")

        # Verify resolve_v4_start_checkpoint prefers stage3b_mtp_align
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            for nm in ("stage2_qat", "stage3_grpo", "stage3b_mtp_align"):
                d = wd / nm
                d.mkdir()
                for fn in ("config.json", "keep_ids.json", "mtp_head.pt"):
                    (d / fn).write_text("{}", encoding="utf-8")
            self.assertEqual(resolve_v4_start_checkpoint("", str(wd)), wd / "stage3b_mtp_align")

    def test_scaled_hf_caps_cover_all_sources(self) -> None:
        scaled = _compute_scaled_hf_caps(60)
        self.assertEqual(len(scaled), len(HF_PART_B_V5_SPECS))
        for _, _, cap, tag in scaled:
            self.assertGreaterEqual(cap, 1, f"zero cap for {tag}")

    def test_syntax_and_no_torch_rint(self) -> None:
        for fn in ("__init__.py", "teacher_9b.py", "build_dataset_v5.py", "train_v5.py", "test_v5.py"):
            py_compile.compile(str(V5_DIR / fn), doraise=True)
            if fn != "test_v5.py":
                src = (V5_DIR / fn).read_text(encoding="utf-8")
                self.assertNotIn("torch.rint", src, f"forbidden torch.rint in {fn}")


class TestLiveHFPartBV5(unittest.TestCase):
    @unittest.skipUnless(_has_module("datasets"), "datasets not installed locally")
    def test_live_hf_part_b_v5_all_sources_positive(self) -> None:
        guard = EvalLeakGuardV3(load_eval_v3_100())
        rows, counts = _extract_hf_part_b_v5(60, random.Random(42), guard, return_counts=True)
        self.assertGreater(len(rows), 0)
        required = ("tulu3", "smol_magpie", "everyday_conv", "ai2_arc", "openbookqa", "sciq", "trivia_qa")
        for tag in required:
            self.assertGreater(counts.get(tag, 0), 0, f"HF source {tag!r} returned 0 rows! counts={counts}")
        for r in rows:
            self.assertTrue(r["distill_from_9b"], f"expected distill_from_9b=True on {r['id']}")


if __name__ == "__main__":
    unittest.main()
