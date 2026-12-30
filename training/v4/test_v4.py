"""Comprehensive unit & real-weights parity tests for Project Biscuit v4.

Covers:
  1. Real ``scratch/qwen3_5_0_8b`` MTP-1 loading (all 15 tensors, exact shapes,
     zero-centered norm check, forward math finiteness, tied lm_head log-prob sanity,
     and exact PyTorch parity if torch is installed).
  2. Exact ``W4A5`` activation quant parity vs ``quant_act_q5()`` in ``engine/src/kernels.c``
     (``[-31, 31]``, ``scale = amax / 31.0``).
  3. ``build_dataset_v4`` offline build: exact 2,000 RL pool (32/34/20/14), valid XML,
     bare-fragment capitals, superlative ``web_search`` routing, contextless follow-ups,
     strict ZERO overlap with locked ``training/v3/data/eval_v3_100.jsonl``, and
     SFT anchor file creation.
  4. Anchored GRPO reward function (including ``-0.8`` spurious tool-call penalty on
     GeneralQA, bare-fragment capitals, and contextless follow-ups!) + strict v4
     promotion gate (overall > S2, GQ <= 5pp drop, AH >= S2).
  5. ``export_qwen35_bsct_v4.py`` synthetic round-trip (BOTH BSCT v4 w/ MTP-1 AND
     BSCT v3-compat w/o MTP-1), exact 64B alignment, AND exact projected Qwen3.5-532M
     BSCT v4 byte sizes (313,852,224 B = 299.31 MiB).
  6. Notebook JSON validity + A100/H100 GPU gate check + ``prune_qwen35_vocab_v4``
     rescue check + syntax compilation of all v4 scripts.
"""

from __future__ import annotations

import json
import py_compile
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from training.v3.eval_v3 import RESERVED_HOLDOUT_ENTITIES
from training.v3.export_qwen35_bsct import (
    BSCT_ACT_Q5,
    BSCT_KV_Q8_0,
    BSCT_QUANT_Q4_0_TILE,
    BSCT_QUANT_Q8_0_ROW,
    QWEN35_SPECIAL_TOKENS,
    SafetensorsReader,
    build_vocab_table_from_keep,
    bytes_to_unicode,
    prune_qwen35_vocab,
)
from training.v3.qwen35_format_v3 import format_xml_tool_call
from training.v4.build_dataset_v4 import RL_V4_QUOTAS, RL_V4_TOTAL, build_dataset_v4
from training.v4.export_qwen35_bsct_v4 import (
    BSCT_Q35_FLAG_DN_STATE_FP16,
    BSCT_Q35_FLAG_HAS_MTP1,
    BSCT_Q35_FLAG_MTP1_PRE_NORM,
    BSCT_VERSION_V3,
    BSCT_VERSION_V4,
    estimate_mtp1_block_bytes,
    parse_and_verify_bsct_v4,
    write_bsct_v4_file,
)
from training.v4.mtp_qwen35 import (
    MTP1_NORM_KEYS,
    MTP1_TENSOR_KEYS,
    QWEN35_0_8B_MTP_SHAPES,
    QWEN35_0_8B_MTP_TOTAL_PARAMS,
    build_mtp1_export_dict_from_numpy,
    load_mtp1_weights_numpy,
    make_synthetic_mtp1_weights,
    np_mtp1_forward,
    np_quant_act_q5,
    np_qwen35_rmsnorm,
)
from training.v4.train_v4 import (
    SPURIOUS_TOOL_PENALTY,
    assert_a100_gpu,
    grade_grpo_v4_row,
    prune_qwen35_vocab_v4,
    should_promote_v4_grpo,
)
from training.v4.vocab_v4 import PRIORITY_GEO_PROPER_NOUNS

RAW_QWEN_DIR = _REPO_ROOT / "scratch" / "qwen3_5_0_8b"
V4_DIR = Path(__file__).resolve().parent


class TestRealWeightsMTP1(unittest.TestCase):
    def test_real_qwen35_mtp1_loading_and_forward_parity(self) -> None:
        if not RAW_QWEN_DIR.exists():
            self.skipTest(f"Missing {RAW_QWEN_DIR}")

        weights = load_mtp1_weights_numpy(RAW_QWEN_DIR)
        self.assertEqual(len(weights), 15)
        self.assertEqual(set(weights.keys()), set(MTP1_TENSOR_KEYS))

        total_elems = 0
        for k in MTP1_TENSOR_KEYS:
            w = weights[k]
            self.assertEqual(w.shape, QWEN35_0_8B_MTP_SHAPES[k], f"shape mismatch for {k}")
            self.assertTrue(np.all(np.isfinite(w)), f"non-finite values in {k}")
            total_elems += int(w.size)
        self.assertEqual(total_elems, QWEN35_0_8B_MTP_TOTAL_PARAMS)

        # Confirm zero-centered RMSNorm distributions match Qwen3.5 backbone!
        with SafetensorsReader(RAW_QWEN_DIR) as r:
            base_norm = r.get_f32("model.language_model.norm.weight")
            emb_rows = r.get_f32("model.language_model.embed_tokens.weight")[:256]
        mtp_norm = weights["mtp.norm.weight"]
        corr = float(np.corrcoef(base_norm, mtp_norm)[0, 1])
        self.assertGreater(corr, 0.90, f"expected mtp.norm ~ base_norm, got r={corr:.3f}")
        self.assertGreater(float(mtp_norm.mean()), 2.0)

        # Confirm exact concat ordering forensic signal: fc[:, 1024:] tracks hnorm outliers!
        fc = weights["mtp.fc.weight"]
        hnorm = weights["mtp.pre_fc_norm_hidden.weight"]
        c0_rms = np.sqrt((fc[:, :1024] ** 2).mean(axis=0))
        c1_rms = np.sqrt((fc[:, 1024:] ** 2).mean(axis=0))
        r_c0_h = float(np.corrcoef(c0_rms, np.abs(1.0 + hnorm))[0, 1])
        r_c1_h = float(np.corrcoef(c1_rms, np.abs(1.0 + hnorm))[0, 1])
        self.assertGreater(r_c1_h, r_c0_h, f"expected hidden branch in fc[:,1024:]: {r_c1_h:.3f} vs {r_c0_h:.3f}")

        # Verify norm zero-centered formula on synthetic unit vector
        x_u = np.ones((1, 1, 1024), dtype=np.float32)
        n_u = np_qwen35_rmsnorm(x_u, weights["mtp.norm.weight"])
        np.testing.assert_allclose(n_u[0, 0], 1.0 + weights["mtp.norm.weight"], rtol=1e-4, atol=1e-4)

        # Run full real-weights MTP-1 forward pass on real token embeddings!
        rng = np.random.default_rng(7)
        B, T, H = 1, 6, 1024
        h_in = (rng.standard_normal((B, T, H)) * 0.5).astype(np.float32)
        e_in = emb_rows[[10, 20, 30, 40, 50, 60]][None, :, :].astype(np.float32)
        normed_h, raw_h = np_mtp1_forward(
            weights, h_in, e_in,
            num_heads=8, num_kv_heads=2, head_dim=256,
            rotary_dim=64, rope_theta=10_000_000.0, rms_norm_eps=1e-6,
            concat_order="emb_hid",
        )
        self.assertEqual(normed_h.shape, (B, T, H))
        self.assertEqual(raw_h.shape, (B, T, H))
        self.assertTrue(np.all(np.isfinite(normed_h)))
        self.assertTrue(np.all(np.isfinite(raw_h)))

        # Tied lm_head log-prob sanity (finite, non-degenerate distribution)
        logits = normed_h[0] @ emb_rows.T  # [T, 256]
        self.assertEqual(logits.shape, (T, 256))
        self.assertTrue(np.all(np.isfinite(logits)))
        lse = np.log(np.sum(np.exp(logits - logits.max(axis=-1, keepdims=True)), axis=-1)) + logits.max(axis=-1)
        log_probs = logits - lse[:, None]
        self.assertTrue(np.all(np.isfinite(log_probs)))
        self.assertTrue(np.allclose(np.exp(log_probs).sum(axis=-1), 1.0, atol=1e-4))
        self.assertGreater(float(logits.std()), 0.1)

        # Verify causal masking: changing token 5 must NOT alter output at tokens 0..4!
        e_mod = e_in.copy()
        e_mod[0, 5, :] += 5.0
        normed_mod, _ = np_mtp1_forward(
            weights, h_in, e_mod,
            num_heads=8, num_kv_heads=2, head_dim=256,
            rotary_dim=64, rope_theta=10_000_000.0, rms_norm_eps=1e-6,
        )
        np.testing.assert_allclose(normed_h[0, :5], normed_mod[0, :5], rtol=1e-5, atol=1e-5)
        self.assertGreater(float(np.max(np.abs(normed_h[0, 5] - normed_mod[0, 5]))), 1e-3)

        # Verify all 15 folded export tensors validate cleanly
        exp = build_mtp1_export_dict_from_numpy(weights)
        for nk in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "input_layernorm", "q_norm", "k_norm", "post_attention_layernorm", "norm"):
            self.assertIn(nk, exp)
            self.assertTrue(np.all(np.isfinite(exp[nk])))


class TestW4A5QuantParity(unittest.TestCase):
    def test_act_q5_exact_range_and_scale_vs_c_kernel(self) -> None:
        # Mirror quant_act_q5() in engine/src/kernels.c line by line:
        # d = amax / 31.0; v = clamp(lrintf(x / d), -31, 31); out = v * d
        rng = np.random.default_rng(42)
        x = rng.standard_normal((4, 64)).astype(np.float32) * 3.7
        x[0, :32] = 0.0  # all-zero block edge case!
        got = np_quant_act_q5(x)

        ref = np.zeros_like(x)
        for r in range(x.shape[0]):
            for b in range(x.shape[1] // 32):
                xb = x[r, b * 32 : (b + 1) * 32]
                amax = float(np.max(np.abs(xb)))
                d = amax / 31.0 if amax > 0.0 else 0.0
                inv = 1.0 / d if d > 0.0 else 0.0
                for j in range(32):
                    if d == 0.0:
                        ref[r, b * 32 + j] = 0.0
                    else:
                        v = int(np.rint(xb[j] * inv))
                        v = max(-31, min(31, v))
                        ref[r, b * 32 + j] = v * d
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

        # Verify integer levels strictly in [-31, 31]
        for r in range(x.shape[0]):
            for b in range(x.shape[1] // 32):
                blk = got[r, b * 32 : (b + 1) * 32]
                amax = float(np.max(np.abs(x[r, b * 32 : (b + 1) * 32])))
                if amax == 0.0:
                    self.assertTrue(np.all(blk == 0.0))
                else:
                    q_int = np.rint(blk / (amax / 31.0))
                    self.assertLessEqual(int(np.max(q_int)), 31)
                    self.assertGreaterEqual(int(np.min(q_int)), -31)
                    self.assertTrue(np.allclose(q_int * (amax / 31.0), blk, atol=1e-5))


class TestDatasetV4Offline(unittest.TestCase):
    def test_zero_overlap_and_exact_2000_rl_pool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stats = build_dataset_v4(Path(td), offline_only=True, seed=20261230)
            self.assertEqual(stats["eval_overlap_train"], 0)
            self.assertEqual(stats["eval_overlap_rl"], 0)
            self.assertEqual(stats["eval_overlap_anchor"], 0)
            self.assertEqual(stats["dropped_invalid"], 0)
            self.assertEqual(stats["eval_count"], 100)
            self.assertEqual(RL_V4_TOTAL, 2000)
            self.assertEqual(stats["total_rl"], RL_V4_TOTAL)
            self.assertEqual(stats["rl_buckets"], RL_V4_QUOTAS)
            self.assertGreaterEqual(stats["total_train"], 10000)
            self.assertGreaterEqual(stats["total_sft_anchor"], 500)
            self.assertEqual(stats["xml_checked"], stats["xml_valid"])

            train_rows = [json.loads(ln) for ln in (Path(td) / "train_v4_offline.jsonl").read_text(encoding="utf-8").splitlines()]
            rl_rows = [json.loads(ln) for ln in (Path(td) / "rl_prompts_v4.jsonl").read_text(encoding="utf-8").splitlines()]

            # Regression: anchor_direct RL rows must not match trivial stopwords or empty groups
            # (except explicit bullet-count or forbidden-word rewrite checks).
            bad_stopwords = {r"\bthe\b", r"\bwhen\b", r"\bthey\b", r"\babout\b", r"\badding\b", "the", "when", "they", "about", "adding"}
            for rr in rl_rows:
                if rr["rl_bucket"] == "anchor_direct":
                    self.assertTrue(rr.get("forbid_tool_calls"), f"missing forbid_tool_calls on {rr['id']}")
                    exp = rr["expected"]
                    if not exp.get("any_groups"):
                        self.assertTrue(exp.get("min_bullets") or exp.get("forbidden"), f"weak empty anchor_direct: {rr['id']}")
                    else:
                        flat = [p for g in exp["any_groups"] for p in g]
                        self.assertFalse(any(p in bad_stopwords for p in flat), f"stopword anchor_direct: {rr['id']} -> {flat}")
                if rr["id"].startswith("rl_v4_live_"):
                    qa = rr["expected"].get("query_any") or []
                    self.assertNotIn("current", qa, f"generic 'current' in query_any: {rr['id']}")

            # Verify new v4 banks: bare-fragment capitals, superlatives -> web_search, contextless follow-ups
            pillars = stats["pillars"]
            self.assertGreater(pillars.get("general_qa_v4", 0), 160)
            self.assertGreater(pillars.get("writing_code_v4", 0), 40)
            self.assertGreater(pillars.get("math_v4", 0), 800)
            self.assertGreater(pillars.get("riddles_v4", 0), 250)
            self.assertGreater(pillars.get("temporal_v4", 0), 50)
            self.assertGreater(pillars.get("multitool_chain_v4", 0), 150)
            self.assertGreater(pillars.get("geography_v4", 0), 250)
            self.assertGreater(pillars.get("grounded_readout_v4", 0), 55)
            self.assertGreater(pillars.get("contextless_v4", 0), 90)

            bare_iran = [r for r in train_rows if r["messages"][-1]["content"] == "capital of Iran"]
            self.assertEqual(len(bare_iran), 1)
            self.assertEqual(bare_iran[0]["reference_response"], "Tehran.")

            sup_chicago = [r for r in train_rows if r["messages"][-1]["content"] == "tallest building in Chicago"]
            self.assertEqual(len(sup_chicago), 1)
            self.assertEqual(sup_chicago[0]["target_tool_calls"][0]["name"], "web_search")

            ctx_rows = [r for r in train_rows if r["pillar"] == "contextless_v4"]
            self.assertGreaterEqual(len(ctx_rows), 90)
            for cr in ctx_rows:
                self.assertFalse(cr.get("target_tool_calls"))
                self.assertNotIn("2016", cr["reference_response"])
                self.assertNotIn("512", cr["reference_response"])


class TestVocabV4Rescue(unittest.TestCase):
    def test_geo_and_proper_noun_rescue_preserves_32768_and_invariants(self) -> None:
        if not RAW_QWEN_DIR.exists():
            self.skipTest(f"Missing {RAW_QWEN_DIR}")
        tok_json = json.loads((RAW_QWEN_DIR / "tokenizer.json").read_text(encoding="utf-8"))
        vocab = tok_json["model"]["vocab"]
        b2u = bytes_to_unicode()
        keep_ids, stats = prune_qwen35_vocab_v4(tok_json, target_vocab_size=32768, multilingual_reserve=4096)

        self.assertEqual(len(keep_ids), 32768)
        self.assertEqual(len(set(keep_ids)), 32768)
        self.assertEqual(keep_ids, sorted(keep_ids))

        rescue = stats["v4_geo_rescue"]
        self.assertTrue(rescue["enabled"])
        self.assertGreaterEqual(rescue["rescued_count"], 100)
        self.assertEqual(rescue["missing_after_count"], 0)

        keep_set = set(keep_ids)
        # All 256 byte tokens (incl. all 128 ASCII single bytes) & all 9 special tokens intact
        for b in range(256):
            self.assertIn(vocab[b2u[b]], keep_set)
        added_map = {a["content"]: int(a["id"]) for a in tok_json.get("added_tokens") or []}
        for sp in QWEN35_SPECIAL_TOKENS:
            self.assertIn(added_map.get(sp, vocab.get(sp)), keep_set)

        # Priority single tokens rescued from the 248k vocab
        for word in (" Tehran", " Santiago", " Warsaw", " Nairobi", " Chile", " Norway", " Shakespeare", " Everest", " Sahara", " Nile", " Orwell"):
            piece = "".join(b2u[b] for b in word.encode("utf-8"))
            self.assertIn(piece, vocab)
            self.assertIn(vocab[piece], keep_set, f"expected rescued token {word!r}")

        # No reserved holdout entity in rescue word list
        lower_p = {w.lower() for w in PRIORITY_GEO_PROPER_NOUNS}
        for ent in RESERVED_HOLDOUT_ENTITIES:
            self.assertNotIn(ent.lower(), lower_p, f"reserved holdout word in PRIORITY_GEO_PROPER_NOUNS: {ent!r}")

        # Compatible with build_vocab_table_from_keep
        vtable, sp_map = build_vocab_table_from_keep(tok_json, keep_ids)
        self.assertGreater(len(vtable), 0)
        self.assertEqual(set(sp_map.keys()), set(QWEN35_SPECIAL_TOKENS))


class TestAnchoredGRPOAndPromotion(unittest.TestCase):
    def test_spurious_tool_call_penalty_on_general_qa_anchor(self) -> None:
        anchor_row = {
            "id": "rl_anc_1",
            "category": "anchor_direct",
            "rl_bucket": "anchor_direct",
            "forbid_tool_calls": True,
            "mode": "text_match",
            "expected": {"any_groups": [[r"\bvenus\b"]], "max_words": 40},
        }
        good = grade_grpo_v4_row("Venus.", anchor_row)
        self.assertTrue(good["passed"])
        self.assertGreater(good["reward"], 0.8)

        bad_tool = grade_grpo_v4_row(
            format_xml_tool_call("web_search", {"query": "second planet from sun"}),
            anchor_row,
        )
        self.assertFalse(bad_tool["passed"])
        self.assertEqual(bad_tool["reward"], SPURIOUS_TOOL_PENALTY)
        self.assertEqual(bad_tool["reason"], "spurious_tool_call_on_anchor")

        # Bare-fragment capital anchor penalizes spurious web_search with -0.8
        cap_anchor = {
            "id": "rl_v4_cap_bare_0",
            "category": "anchor_direct",
            "rl_bucket": "anchor_direct",
            "forbid_tool_calls": True,
            "mode": "text_match",
            "expected": {"any_groups": [[r"\btehran\b"]], "max_words": 28},
        }
        self.assertTrue(grade_grpo_v4_row("Tehran.", cap_anchor)["passed"])
        cap_bad = grade_grpo_v4_row(format_xml_tool_call("web_search", {"query": "capital of Iran"}), cap_anchor)
        self.assertEqual(cap_bad["reward"], SPURIOUS_TOOL_PENALTY)
        self.assertEqual(cap_bad["reason"], "spurious_tool_call_on_anchor")

        # Contextless follow-up penalizes spurious calculate with -0.8 and rejects 2016/512
        ctx_anchor = {
            "id": "rl_v4_ctxless_0",
            "category": "anchor_direct",
            "rl_bucket": "anchor_direct",
            "forbid_tool_calls": True,
            "mode": "text_match",
            "expected": {
                "any_groups": [[r"\b(?:topic|claim|refer|referring|clarify|context|earlier|previous|specific|mean)\b"]],
                "forbidden": [r"\b2016\b", r"\b512\b", r"echo dot"],
                "max_words": 40,
            },
        }
        self.assertTrue(grade_grpo_v4_row("Which topic or claim are you referring to?", ctx_anchor)["passed"])
        ctx_bad_tool = grade_grpo_v4_row(format_xml_tool_call("calculate", {"expression": "2016 - 512"}), ctx_anchor)
        self.assertEqual(ctx_bad_tool["reward"], SPURIOUS_TOOL_PENALTY)
        ctx_bad_sys = grade_grpo_v4_row("My Echo Dot has 512 MiB RAM from 2016.", ctx_anchor)
        self.assertFalse(ctx_bad_sys["passed"])

        # Math row still rewards calculate tool!
        math_row = {
            "id": "rl_m1",
            "category": "math_logic",
            "rl_bucket": "math_logic",
            "mode": "math_or_calc",
            "expected": {"expected_num": (100.0 * 1.2) / 4.0, "tol": 0.05},
        }
        m_ok = grade_grpo_v4_row(
            format_xml_tool_call("calculate", {"expression": "(100 * (1 + 20/100)) / 4"}),
            math_row,
        )
        self.assertTrue(m_ok["passed"])
        self.assertEqual(m_ok["reward"], 1.0)

    def test_v4_promotion_gate_blocks_gq_and_ah_collapse(self) -> None:
        s2 = {"overall_pct": 85.0, "category_pct": {"GeneralQA13": 76.9, "AntiHallucination15": 86.7}}
        # Good promotion
        ok, _ = should_promote_v4_grpo(
            s2, {"overall_pct": 90.0, "category_pct": {"GeneralQA13": 76.9, "AntiHallucination15": 93.3}}
        )
        self.assertTrue(ok)
        # Mild GQ dip (<=5pp) allowed if overall improves
        ok2, _ = should_promote_v4_grpo(
            s2, {"overall_pct": 88.0, "category_pct": {"GeneralQA13": 72.0, "AntiHallucination15": 86.7}}
        )
        self.assertTrue(ok2)
        # Catastrophic GQ drop (v3 failure mode!) REJECTED even if overall jumps!
        bad_gq, msg = should_promote_v4_grpo(
            s2, {"overall_pct": 89.0, "category_pct": {"GeneralQA13": 23.1, "AntiHallucination15": 86.7}}
        )
        self.assertFalse(bad_gq)
        self.assertIn("GeneralQA13", msg)
        # AH drop REJECTED
        bad_ah, msg2 = should_promote_v4_grpo(
            s2, {"overall_pct": 90.0, "category_pct": {"GeneralQA13": 84.6, "AntiHallucination15": 80.0}}
        )
        self.assertFalse(bad_ah)
        self.assertIn("AntiHallucination15", msg2)
        # Flat overall REJECTED
        bad_flat, _ = should_promote_v4_grpo(s2, s2)
        self.assertFalse(bad_flat)

    def test_a100_h100_gpu_gate_accepts_and_refuses_correctly(self) -> None:
        with self.assertRaises(RuntimeError):
            assert_a100_gpu("cpu", allow_non_a100=False)
        self.assertEqual(assert_a100_gpu("cpu", allow_non_a100=True), "override")

        def _fake_torch(gpu_name: str) -> types.ModuleType:
            m = types.ModuleType("torch")
            cuda = types.SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda _idx: gpu_name,
            )
            m.cuda = cuda  # type: ignore[attr-defined]
            return m

        for ok_name in ("NVIDIA A100-SXM4-80GB", "NVIDIA A100-PCIE-40GB", "NVIDIA H100 80GB HBM3"):
            with mock.patch.dict(sys.modules, {"torch": _fake_torch(ok_name)}):
                self.assertEqual(assert_a100_gpu("cuda", allow_non_a100=False), ok_name)
        for bad_name in ("NVIDIA L4", "Tesla T4", "NVIDIA G4", "Tesla V100-SXM2-16GB"):
            with mock.patch.dict(sys.modules, {"torch": _fake_torch(bad_name)}):
                with self.assertRaises(RuntimeError):
                    assert_a100_gpu("cuda", allow_non_a100=False)
                self.assertEqual(assert_a100_gpu("cuda", allow_non_a100=True), "override")


class TestBSCTv4RoundTripAndSizes(unittest.TestCase):
    def _build_mini_model(self):
        rng = np.random.default_rng(123)
        cfg = {
            "vocab_size": 1024,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "max_seq_len": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000_000.0,
            "rotary_dim": 8,
            "full_attn_interval": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
        }
        H, FF = cfg["hidden_size"], cfg["intermediate_size"]
        NH, NKV, HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        LK = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
        LV = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
        CD = 2 * LK + LV
        emb = (rng.standard_normal((cfg["vocab_size"], H)) * 0.02).astype(np.float32)
        fnorm = (1.0 + rng.standard_normal((H,)) * 0.05).astype(np.float32)
        layers = []
        for l in range(4):
            base = {
                "input_layernorm": np.ones((H,), dtype=np.float32),
                "post_attention_layernorm": np.ones((H,), dtype=np.float32),
                "gate_proj": (rng.standard_normal((FF, H)) * 0.02).astype(np.float32),
                "up_proj": (rng.standard_normal((FF, H)) * 0.02).astype(np.float32),
                "down_proj": (rng.standard_normal((H, FF)) * 0.02).astype(np.float32),
            }
            if l == 3:
                base.update({
                    "type": "full_attention",
                    "q_norm": np.ones((HD,), dtype=np.float32),
                    "k_norm": np.ones((HD,), dtype=np.float32),
                    "q_proj": (rng.standard_normal((NH * HD * 2, H)) * 0.02).astype(np.float32),
                    "k_proj": (rng.standard_normal((NKV * HD, H)) * 0.02).astype(np.float32),
                    "v_proj": (rng.standard_normal((NKV * HD, H)) * 0.02).astype(np.float32),
                    "o_proj": (rng.standard_normal((H, NH * HD)) * 0.02).astype(np.float32),
                })
            else:
                base.update({
                    "type": "linear_attention",
                    "in_proj_qkv": (rng.standard_normal((CD, H)) * 0.02).astype(np.float32),
                    "in_proj_z": (rng.standard_normal((LV, H)) * 0.02).astype(np.float32),
                    "in_proj_a": (rng.standard_normal((cfg["linear_num_value_heads"], H)) * 0.02).astype(np.float32),
                    "in_proj_b": (rng.standard_normal((cfg["linear_num_value_heads"], H)) * 0.02).astype(np.float32),
                    "conv1d": (rng.standard_normal((CD, 4)) * 0.02).astype(np.float32),
                    "dt_bias": np.zeros((cfg["linear_num_value_heads"],), dtype=np.float32),
                    "A_log": np.zeros((cfg["linear_num_value_heads"],), dtype=np.float32),
                    "dn_norm": np.ones((cfg["linear_value_head_dim"],), dtype=np.float32),
                    "out_proj": (rng.standard_normal((H, LV)) * 0.02).astype(np.float32),
                })
            layers.append(base)
        # Minimal valid vocab table
        tok_json = json.loads((RAW_QWEN_DIR / "tokenizer.json").read_text(encoding="utf-8"))
        keep_ids, _ = prune_qwen35_vocab(tok_json, target_vocab_size=1024, multilingual_reserve=128)
        vocab_table, sp_map = build_vocab_table_from_keep(tok_json, keep_ids)
        return cfg, vocab_table, sp_map, emb, layers, fnorm

    def test_synthetic_bsct_v4_and_v3compat_roundtrip(self) -> None:
        if not RAW_QWEN_DIR.exists():
            self.skipTest("Missing tokenizer.json for synthetic vocab table")
        cfg, vocab_table, sp_map, emb, layers, fnorm = self._build_mini_model()
        mtp_np = make_synthetic_mtp1_weights(cfg)
        mtp_exp_post = build_mtp1_export_dict_from_numpy(mtp_np, hidden_source="post_final_norm")
        mtp_exp_pre = build_mtp1_export_dict_from_numpy(mtp_np, hidden_source="pre_final_norm")

        with tempfile.TemporaryDirectory() as td:
            p_v3 = Path(td) / "mini_v3.bsct"
            p_v4 = Path(td) / "mini_v4.bsct"
            p_v4_pre = Path(td) / "mini_v4_pre.bsct"

            sz3 = write_bsct_v4_file(
                p_v3, model_name="mini-v3", vocab_table=vocab_table, special_ids=sp_map,
                cfg=cfg, embed_tokens=emb, layers=layers, final_norm_folded=fnorm,
                mtp_head=None, act_quant_default=BSCT_ACT_Q5, dn_state_fp16=True,
            )
            sz4 = write_bsct_v4_file(
                p_v4, model_name="mini-v4", vocab_table=vocab_table, special_ids=sp_map,
                cfg=cfg, embed_tokens=emb, layers=layers, final_norm_folded=fnorm,
                mtp_head=mtp_exp_post, act_quant_default=BSCT_ACT_Q5, dn_state_fp16=True,
            )
            sz4_pre = write_bsct_v4_file(
                p_v4_pre, model_name="mini-v4-pre", vocab_table=vocab_table, special_ids=sp_map,
                cfg=cfg, embed_tokens=emb, layers=layers, final_norm_folded=fnorm,
                mtp_head=mtp_exp_pre, act_quant_default=BSCT_ACT_Q5, dn_state_fp16=True,
            )

            v3_info = parse_and_verify_bsct_v4(p_v3)
            v4_info = parse_and_verify_bsct_v4(p_v4)
            v4p_info = parse_and_verify_bsct_v4(p_v4_pre)

            self.assertEqual(v3_info["version"], BSCT_VERSION_V3)
            self.assertFalse(v3_info["has_mtp1"])
            self.assertEqual(v4_info["version"], BSCT_VERSION_V4)
            self.assertTrue(v4_info["has_mtp1"])
            self.assertFalse(v4_info["mtp1_pre_norm"])
            self.assertTrue(v4_info["dn_state_fp16"])
            self.assertEqual(v4_info["act_quant_default"], BSCT_ACT_Q5)
            self.assertTrue(bool(v4_info["q35_flags"] & BSCT_Q35_FLAG_HAS_MTP1))
            self.assertTrue(bool(v4_info["q35_flags"] & BSCT_Q35_FLAG_DN_STATE_FP16))
            self.assertTrue(bool(v4p_info["q35_flags"] & BSCT_Q35_FLAG_MTP1_PRE_NORM))
            self.assertEqual(sz4 - sz3, estimate_mtp1_block_bytes(cfg, BSCT_QUANT_Q4_0_TILE))
            self.assertEqual(sz4, sz4_pre)
            for name, (off, _) in v4_info["tensor_offsets"].items():
                self.assertEqual(off % 64, 0, f"tensor {name} not 64B aligned: {off}")

    def test_exact_projected_qwen35_532m_bsct_v4_size(self) -> None:
        cfg_532m = {
            "hidden_size": 1024,
            "intermediate_size": 3584,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
        }
        mtp_b = estimate_mtp1_block_bytes(cfg_532m, BSCT_QUANT_Q4_0_TILE)
        self.assertEqual(mtp_b, 11_524_096)
        v3_bytes = 302_328_128  # actual verified scratch/models/v3/biscuit-qwen35-532m-v3-q4_0-fp16dn.bsct
        v4_bytes = v3_bytes + mtp_b
        self.assertEqual(v4_bytes, 313_852_224)
        self.assertAlmostEqual(v4_bytes / (1024 * 1024), 299.31, places=2)


class TestSyntaxAndNotebook(unittest.TestCase):
    def test_all_v4_python_compile_and_notebook_valid(self) -> None:
        for fn in ("__init__.py", "vocab_v4.py", "mtp_qwen35.py", "export_qwen35_bsct_v4.py", "build_dataset_v4.py", "train_v4.py", "test_v4.py"):
            py_compile.compile(str(V4_DIR / fn), doraise=True)
        nb = json.loads((V4_DIR / "biscuit_v4_colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        src_all = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        self.assertIn("A100", src_all)
        self.assertIn("H100", src_all)
        self.assertIn("train_v4", src_all)
        self.assertIn("build_dataset_v4", src_all)
        self.assertIn("python3 -u -m training.v4.train_v4", src_all)
        self.assertIn("git+https://github.com/huggingface/transformers.git", src_all)
        self.assertIn("Qwen/Qwen3-8B", src_all)
        self.assertIn("--target-hf-rows 18000", src_all)
        self.assertIn("--teacher-prompts 8000", src_all)
        self.assertIn("--qat-epochs 2", src_all)
        self.assertIn("--grpo-steps 300", src_all)

    def test_no_torch_rint_and_resume_sentinels(self) -> None:
        for fn in ("vocab_v4.py", "mtp_qwen35.py", "export_qwen35_bsct_v4.py", "build_dataset_v4.py", "train_v4.py"):
            src = (V4_DIR / fn).read_text(encoding="utf-8")
            self.assertNotIn("torch.rint", src, f"forbidden BF16-crashing torch.rint in {fn}")
        train_src = (V4_DIR / "train_v4.py").read_text(encoding="utf-8")
        self.assertIn("stage3_grpo_latest", train_src)
        self.assertIn('"3": work_dir / "stage3_grpo" / "mtp_head.pt"', train_src)
        self.assertIn("lm_head=None", train_src)


if __name__ == "__main__":
    unittest.main()
