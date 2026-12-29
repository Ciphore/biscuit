"""Comprehensive unit tests for Project Biscuit v2 (zero GPU/torch required)."""

from __future__ import annotations

import ast
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.bsct_format import (
    ACT_Q5_S8,
    HEADER_STRUCT as V1_HEADER_STRUCT,
    QUANT_Q4_0_TILE,
    matrix_byte_size,
    quant_dequant_act,
)
from training.v2.bsct_v2 import (
    ARCH_QWEN3,
    BSCT_V2_HEADER_SIZE,
    BSCT_V2_HEADER_STRUCT,
    BSCT_V2_VERSION,
    KV_QUANT_FP16,
    KV_QUANT_Q8_0,
    QWEN3_474M_CONFIG,
    QWEN3_SPECIAL_TOKEN_STRS,
    TOK_TYPE_GPT2_BYTE_BPE,
    BsctQwen3Tokenizer,
    _apply_rope_half_split,
    _rms_norm,
    _silu,
    bsct_v2_reference_forward,
    build_tiny_qwen3_fixture,
    build_tiny_qwen3_tokenizer_json,
    bytes_to_unicode,
    header_field_offsets,
    load_bsct_v2,
    parse_bsct_v2_header,
)
from training.v2.bundle_v2 import INCLUDE_PATHS, build_bundle
from training.v2.eval_world_100 import (
    DEFAULT_WORLD_EVAL_PATH,
    aggregate_world_100,
    build_world_100_cases,
    grade_eval_400_qwen3,
    grade_world_case,
    load_world_100,
    write_world_100,
)
from training.v2.qwen3_format import (
    NON_THINKING_PREFIX,
    QWEN3_SYSTEM_PROMPT,
    TOK_IM_END,
    TOK_IM_START,
    TOK_TC_END,
    TOK_TC_START,
    TOK_TR_END,
    TOK_TR_START,
    Qwen3ToolFSM,
    estimate_qwen3_tokens,
    format_qwen3_tool_call,
    parse_qwen3_tool_calls,
    render_qwen3_prompt,
    render_qwen3_system_block,
)
from training.v2.synth_dataset_v2 import EvalLeakGuardV2, build_datasets_v2, is_clean_reply
from training.v2.train_qwen3_v2 import should_promote_stage4
from training.v2.vocab_surgery_qwen3 import (
    build_pruned_qwen3_tokenizer_json,
    select_pruned_qwen3_vocab,
)


class TestBsctV2HeaderAndExport(unittest.TestCase):
    def test_header_exact_offsets_match_v1_engine_c_struct(self) -> None:
        self.assertEqual(BSCT_V2_HEADER_STRUCT.size, 512)
        self.assertEqual(V1_HEADER_STRUCT.size, 512)
        offsets = header_field_offsets()
        # Verify v1 base fields unchanged at 0x00..0xD7
        self.assertEqual(offsets["magic"], 0x00)
        self.assertEqual(offsets["version"], 0x04)
        self.assertEqual(offsets["vocab_size"], 0x08)
        self.assertEqual(offsets["hidden_size"], 0x0C)
        self.assertEqual(offsets["intermediate_size"], 0x10)
        self.assertEqual(offsets["num_layers"], 0x14)
        self.assertEqual(offsets["num_heads"], 0x18)
        self.assertEqual(offsets["num_kv_heads"], 0x1C)
        self.assertEqual(offsets["head_dim"], 0x20)
        self.assertEqual(offsets["sliding_window"], 0x24)
        self.assertEqual(offsets["sliding_window_pattern"], 0x28)
        self.assertEqual(offsets["max_seq_len"], 0x2C)
        self.assertEqual(offsets["body_quant"], 0x30)
        self.assertEqual(offsets["lm_head_quant"], 0x34)
        self.assertEqual(offsets["act_quant_default"], 0x38)
        self.assertEqual(offsets["bos_id"], 0x3C)
        self.assertEqual(offsets["eos_id"], 0x40)
        self.assertEqual(offsets["eot_id"], 0x44)
        self.assertEqual(offsets["sot_id"], 0x48)
        self.assertEqual(offsets["rope_local_theta"], 0x68)
        self.assertEqual(offsets["rope_global_theta"], 0x6C)
        self.assertEqual(offsets["rms_norm_eps"], 0x70)
        self.assertEqual(offsets["query_pre_attn_scalar"], 0x74)
        self.assertEqual(offsets["vocab_table_offset"], 0x78)
        self.assertEqual(offsets["vocab_table_bytes"], 0x80)
        self.assertEqual(offsets["weights_offset"], 0x88)
        self.assertEqual(offsets["total_bytes"], 0x90)
        self.assertEqual(offsets["model_name"], 0x98)
        # Verify v2 extensions right at reserved[0] = 0xD8 (216)
        self.assertEqual(offsets["arch_type"], 0xD8)
        self.assertEqual(offsets["kv_quant"], 0xDC)
        self.assertEqual(offsets["tok_type"], 0xE0)
        self.assertEqual(offsets["im_start_id"], 0xE4)
        self.assertEqual(offsets["im_end_id"], 0xE8)
        self.assertEqual(offsets["think_start_id"], 0xEC)
        self.assertEqual(offsets["think_end_id"], 0xF0)
        self.assertEqual(offsets["tc_start_id"], 0xF4)
        self.assertEqual(offsets["tc_end_id"], 0xF8)
        self.assertEqual(offsets["tr_start_id"], 0xFC)
        self.assertEqual(offsets["tr_end_id"], 0x100)

    def test_qwen3_474m_exact_param_and_byte_budget(self) -> None:
        c = QWEN3_474M_CONFIG
        V, H, FF, L = c["vocab_size"], c["hidden_size"], c["intermediate_size"], c["num_layers"]
        qd, kvd, hd = c["num_heads"] * c["head_dim"], c["num_kv_heads"] * c["head_dim"], c["head_dim"]
        params = V * H + L * ((qd + 2 * kvd) * H + H * qd + 2 * FF * H + H * FF + 2 * H + 2 * hd) + H
        self.assertEqual(params, 474_021_888)
        weight_bytes = matrix_byte_size(V, H, QUANT_Q4_0_TILE) + L * (
            matrix_byte_size(qd + 2 * kvd, H, QUANT_Q4_0_TILE)
            + matrix_byte_size(H, qd, QUANT_Q4_0_TILE)
            + matrix_byte_size(2 * FF, H, QUANT_Q4_0_TILE)
            + matrix_byte_size(H, FF, QUANT_Q4_0_TILE)
            + 2 * H * 4
            + 2 * hd * 4
        ) + H * 4
        self.assertAlmostEqual(weight_bytes / (1024 ** 2), 254.50, places=2)

    def test_export_load_alignment_and_reserved_zeroed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny_qwen3.bsct"
            hdr, sd, _ = build_tiny_qwen3_fixture(p)
            raw = p.read_bytes()
            self.assertEqual(len(raw), hdr["total_bytes"])
            self.assertEqual(hdr["version"], BSCT_V2_VERSION)
            self.assertEqual(hdr["arch_type"], ARCH_QWEN3)
            self.assertEqual(hdr["kv_quant"], KV_QUANT_Q8_0)
            self.assertEqual(hdr["tok_type"], TOK_TYPE_GPT2_BYTE_BPE)
            self.assertEqual(hdr["vocab_table_offset"], BSCT_V2_HEADER_SIZE)
            self.assertEqual(hdr["vocab_table_offset"] % 64, 0)
            self.assertEqual(hdr["weights_offset"] % 64, 0)
            # Reserved tail bytes 0x104..0x1FF must be zeroed
            self.assertEqual(raw[0x104:0x200], b"\x00" * 252)

            loaded = load_bsct_v2(p)
            # Plain Qwen3 norms (NOT +1.0 pre-folded!)
            np.testing.assert_allclose(loaded.final_norm, sd["model.norm.weight"], atol=1e-6)
            np.testing.assert_allclose(loaded.layers[0].q_norm, sd["model.layers.0.self_attn.q_norm.weight"], atol=1e-6)
            np.testing.assert_allclose(loaded.layers[0].k_norm, sd["model.layers.0.self_attn.k_norm.weight"], atol=1e-6)
            # Check header special token IDs match tokenizer
            self.assertEqual(loaded.tokenizer.piece_str(hdr["im_start_id"]), TOK_IM_START)
            self.assertEqual(loaded.tokenizer.piece_str(hdr["im_end_id"]), TOK_IM_END)
            self.assertEqual(loaded.tokenizer.piece_str(hdr["tc_start_id"]), TOK_TC_START)
            self.assertEqual(loaded.tokenizer.piece_str(hdr["tc_end_id"]), TOK_TC_END)
            self.assertEqual(loaded.tokenizer.piece_str(hdr["tr_start_id"]), TOK_TR_START)
            self.assertEqual(loaded.tokenizer.piece_str(hdr["tr_end_id"]), TOK_TR_END)
            self.assertEqual(loaded.tokenizer.piece_str(hdr["think_start_id"]), "<think>")
            self.assertEqual(loaded.tokenizer.piece_str(hdr["think_end_id"]), "</think>")

    def test_qwen3_reference_forward_parity_fp16_and_q8kv(self) -> None:
        """Compare bsct_v2_reference_forward against an independent Qwen3 math implementation."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny_qwen3.bsct"
            hdr, _, _ = build_tiny_qwen3_fixture(p, kv_quant=KV_QUANT_Q8_0)
            model = load_bsct_v2(p)
            seq = [hdr["im_start_id"], 104, 101, 108, 108, 111, hdr["im_end_id"]]

            # Independent naive multi-position matrix Qwen3 forward pass on dequantized BSCT weights
            emb = model.embed_tokens
            x = emb[seq].copy()  # (T, H) — NO sqrt(H) scale!
            T = len(seq)
            n_h, n_kv, hd = hdr["num_heads"], hdr["num_kv_heads"], hdr["head_dim"]
            eps = hdr["rms_norm_eps"]
            theta = hdr["rope_global_theta"]
            scale = 1.0 / math.sqrt(hd)
            for lw in model.layers:
                h = _rms_norm(x, lw.input_layernorm, eps)
                qkv = h @ lw.qkv_proj.T
                qd, kvd = n_h * hd, n_kv * hd
                q = qkv[:, :qd].reshape(T, n_h, hd)
                k = qkv[:, qd : qd + kvd].reshape(T, n_kv, hd)
                v = qkv[:, qd + kvd :].reshape(T, n_kv, hd)
                q = _rms_norm(q, lw.q_norm, eps)
                k = _rms_norm(k, lw.k_norm, eps)
                for pos in range(T):
                    q[pos] = _apply_rope_half_split(q[pos], pos, theta)
                    k[pos] = _apply_rope_half_split(k[pos], pos, theta)
                attn = np.zeros((T, n_h, hd), dtype=np.float32)
                gs = n_h // n_kv
                for head in range(n_h):
                    kvh = head // gs
                    scores = (q[:, head, :] @ k[:, kvh, :].T) * scale
                    mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
                    s = scores + mask
                    s -= np.max(s, axis=-1, keepdims=True)
                    probs = np.exp(s) / np.sum(np.exp(s), axis=-1, keepdims=True)
                    attn[:, head, :] = probs @ v[:, kvh, :]
                x = x + attn.reshape(T, qd) @ lw.o_proj.T
                h2 = _rms_norm(x, lw.post_attention_layernorm, eps)
                gu = h2 @ lw.gate_up_proj.T
                ff = _silu(gu[:, : hdr["intermediate_size"]]) * gu[:, hdr["intermediate_size"] :]
                x = x + ff @ lw.down_proj.T
            ref_logits = _rms_norm(x[-1], model.final_norm, eps) @ emb.T

            got_fp32 = bsct_v2_reference_forward(model, seq, act_mode="fp32", kv_quant_mode="fp32")
            got_q8kv = bsct_v2_reference_forward(model, seq, act_mode="fp32", kv_quant_mode="q8_0")
            got_q5_q8kv = bsct_v2_reference_forward(model, seq, act_mode="q5", kv_quant_mode="q8_0")

            def _cos(a: np.ndarray, b: np.ndarray) -> float:
                return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

            self.assertGreater(_cos(ref_logits, got_fp32), 0.999999)
            self.assertLess(float(np.max(np.abs(ref_logits - got_fp32))), 1e-5)
            self.assertGreater(_cos(ref_logits, got_q8kv), 0.9999)
            self.assertGreater(_cos(ref_logits, got_q5_q8kv), 0.995)


class TestQwen3TokenizerAndSurgery(unittest.TestCase):
    def test_gpt2_byte_bpe_roundtrip_and_specials(self) -> None:
        tok_json = build_tiny_qwen3_tokenizer_json(320)
        tok = BsctQwen3Tokenizer.from_tokenizer_json(tok_json)
        samples = [
            "hello world",
            "What's 25% off $80?\nNew line\tand emojis 🔥🚀",
            "Unicode: Zürich, São Paulo, 東京, Москва",
            "Hex #00e5ff, temp 46.2°C",
            f"{TOK_IM_START}user\nhello{TOK_IM_END}\n{TOK_IM_START}assistant\n{NON_THINKING_PREFIX}hi!{TOK_IM_END}",
            format_qwen3_tool_call("calculate", {"expression": "(247 * 1.2) / 3"}),
        ]
        for s in samples:
            ids = tok.encode(s)
            self.assertEqual(tok.decode(ids, skip_special=False), s)
        # Ensure atomic special token matched as single ID
        im_start_id = tok.token_to_id(TOK_IM_START)
        self.assertIsNotNone(im_start_id)
        self.assertEqual(tok.encode(TOK_IM_START), [im_start_id])

    def test_vocab_surgery_preserves_bytes_specials_and_merge_closure(self) -> None:
        orig = build_tiny_qwen3_tokenizer_json(320)
        keep_ids = select_pruned_qwen3_vocab(orig, target_vocab_size=288)
        self.assertEqual(len(keep_ids), 288)
        pruned, sp_map = build_pruned_qwen3_tokenizer_json(orig, keep_ids)

        # All 9 specials retained and mapped < 288
        for sp in QWEN3_SPECIAL_TOKEN_STRS:
            self.assertIn(sp, sp_map)
            self.assertLess(sp_map[sp], 288)

        # All 256 GPT-2 base single-byte pieces retained
        b2u = bytes_to_unicode()
        for b in range(256):
            self.assertIn(b2u[b], pruned["model"]["vocab"])

        # Strict merge-dependency closure
        pv = pruned["model"]["vocab"]
        for ls, rs in pruned["model"]["merges"]:
            self.assertIn(ls, pv)
            self.assertIn(rs, pv)
            self.assertIn(ls + rs, pv)

        # Roundtrip works on pruned tokenizer with zero <unk>
        ptok = BsctQwen3Tokenizer.from_tokenizer_json(pruned)
        text = "Who is Elon Musk? 🚀 東京 #ff2a2a"
        self.assertEqual(ptok.decode(ptok.encode(text), skip_special=False), text)


class TestQwen3FormatAndFSM(unittest.TestCase):
    def test_pinned_prefix_budget_and_no_u_b_leaks(self) -> None:
        sys_block = render_qwen3_system_block()
        toks = estimate_qwen3_tokens(sys_block)
        self.assertLessEqual(toks, 300, f"Pinned prefix too large: {toks} tokens")
        self.assertNotIn("U:", QWEN3_SYSTEM_PROMPT)
        self.assertNotIn("B:", QWEN3_SYSTEM_PROMPT)
        self.assertNotIn("diagnostic script", QWEN3_SYSTEM_PROMPT.lower())
        self.assertNotIn("checking for dust", QWEN3_SYSTEM_PROMPT.lower())

        rendered = render_qwen3_prompt(
            [{"role": "user", "content": "What does the cow say?"}],
            add_generation_prompt=True,
            non_thinking=True,
        )
        self.assertTrue(rendered.endswith(f"{TOK_IM_START}assistant\n{NON_THINKING_PREFIX}"))
        self.assertIn("<tools>", rendered)
        self.assertIn("</tools>", rendered)

    def test_qwen3_tool_call_parser_strictness(self) -> None:
        valid = format_qwen3_tool_call("calculate", {"expression": "(247 * 1.2) / 3"})
        p = parse_qwen3_tool_calls(f"{NON_THINKING_PREFIX}{valid}{TOK_IM_END}")
        self.assertTrue(p.ok)
        self.assertEqual(len(p.calls), 1)
        self.assertEqual(p.calls[0].name, "calculate")
        self.assertEqual(p.calls[0].arguments["expression"], "(247 * 1.2) / 3")

        bad_json = f"{TOK_TC_START}{{not valid json}}{TOK_TC_END}"
        pb = parse_qwen3_tool_calls(bad_json)
        self.assertFalse(pb.ok)
        self.assertTrue(pb.errors)

        unclosed = f'{TOK_TC_START}\n{{"name": "get_time", "arguments": {{"timezone": "UTC"}}}}'
        pu = parse_qwen3_tool_calls(unclosed)
        self.assertFalse(pu.ok)

    def test_qwen3_fsm_blocks_invalid_and_forces_im_end(self) -> None:
        tok = BsctQwen3Tokenizer.from_tokenizer_json(build_tiny_qwen3_tokenizer_json(320))
        fsm = Qwen3ToolFSM.from_bsct_tokenizer(tok)
        tc_start = tok.token_to_id(TOK_TC_START)
        tc_end = tok.token_to_id(TOK_TC_END)
        im_end = tok.token_to_id(TOK_IM_END)
        assert tc_start is not None and tc_end is not None and im_end is not None

        fsm.feed_token(tc_start)
        self.assertEqual(fsm.state, "IN_CALL")
        # Premature close tag must be blocked
        self.assertFalse(fsm.allows_token(tc_end))
        self.assertFalse(fsm.allows_token(im_end))

        # Feed valid JSON char-by-char via byte tokens
        payload = '{"name": "get_device_telemetry", "arguments": {}}'
        for tid in tok.encode(payload):
            self.assertTrue(fsm.allows_token(tid), f"Blocked valid token {tok.piece_str(tid)!r} at buf={fsm.buf!r}")
            fsm.feed_token(tid)
        self.assertTrue(fsm.allows_token(tc_end))
        fsm.feed_token(tc_end)
        self.assertEqual(fsm.state, "AFTER_CALL")
        # Only <|im_end|> allowed after </tool_call>
        logits = np.zeros(tok.vocab_size, dtype=np.float32)
        masked = fsm.apply_mask_numpy(logits)
        self.assertTrue(np.isfinite(masked[im_end]))
        self.assertEqual(int(np.sum(np.isfinite(masked))), 1)


class TestEvalWorld100AndGraders(unittest.TestCase):
    def test_world_100_stratification_and_file(self) -> None:
        cases = build_world_100_cases()
        self.assertEqual(len(cases), 100)
        counts = {}
        for c in cases:
            counts[c["category"]] = counts.get(c["category"], 0) + 1
        self.assertEqual(counts["public_figures"], 25)
        self.assertEqual(counts["geography"], 20)
        self.assertEqual(counts["common_sense"], 20)
        self.assertEqual(counts["science_tech"], 20)
        self.assertEqual(counts["math_word_problems"], 15)

        if not DEFAULT_WORLD_EVAL_PATH.exists():
            write_world_100(DEFAULT_WORLD_EVAL_PATH)
        loaded = load_world_100(DEFAULT_WORLD_EVAL_PATH)
        self.assertEqual(len(loaded), 100)

    def test_world_100_fact_math_and_leak_graders(self) -> None:
        rows = load_world_100(DEFAULT_WORLD_EVAL_PATH)
        elon = next(r for r in rows if "Elon Musk" in r["messages"][0]["content"])
        cow = next(r for r in rows if "cow say" in r["messages"][0]["content"])
        split247 = next(r for r in rows if "247" in r["messages"][0]["content"])

        self.assertTrue(grade_world_case("Elon Musk leads Tesla, SpaceX, and X.", elon)["passed"])
        self.assertFalse(grade_world_case("Elon Musk is a chef in Paris.", elon)["passed"])
        self.assertFalse(grade_world_case("Tesla and SpaceX.\nU: hi\nB: yo", elon)["passed"])
        self.assertFalse(grade_world_case("Running a diagnostic script checking for dust.", elon)["passed"])
        self.assertFalse(grade_world_case(format_qwen3_tool_call("get_weather", {"location": "Mars"}), elon)["passed"])

        self.assertTrue(grade_world_case("A cow says moo.", cow)["passed"])
        self.assertFalse(grade_world_case("Smooth operator.", cow)["passed"])  # word-boundary guard!

        # Equivalent algebra must PASS via numerical evaluation!
        eq_expr = format_qwen3_tool_call("calculate", {"expression": "247 * 1.20 / 3"})
        self.assertTrue(grade_world_case(eq_expr, split247)["passed"])
        alt_expr = format_qwen3_tool_call("calculate", {"expression": "(247 + 247 * 0.2) / 3"})
        self.assertTrue(grade_world_case(alt_expr, split247)["passed"])
        bad_expr = format_qwen3_tool_call("calculate", {"expression": "247 / 3"})
        self.assertFalse(grade_world_case(bad_expr, split247)["passed"])

        # eval_400 Qwen3 adapter
        sample_400 = {
            "id": "t1",
            "category": "math_time",
            "task_type": "tool_call",
            "expected": {"expect_tool": True, "tool_calls": [{"name": "calculate", "arguments": {"expression": "(247.5 * 1.2) / 3"}}]},
        }
        g = grade_eval_400_qwen3(format_qwen3_tool_call("calculate", {"expression": "247.5 * 1.2 / 3"}), sample_400)
        self.assertTrue(g["exact_match"])
        self.assertEqual(g["reward"], 1.0)


class TestSynthDatasetV2AndPromotionGate(unittest.TestCase):
    def test_synth_dataset_v2_leak_free_ratios_and_quality(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stats = build_datasets_v2(
                Path(tmp),
                total_train=9000,
                total_rl=800,
                replay_ratio=0.45,
                use_hf=False,
                seed=123,
            )
            self.assertEqual(stats["total_train"], 9000)
            self.assertEqual(stats["total_rl"], 800)
            self.assertEqual(stats["eval_overlap_train"], 0)
            self.assertEqual(stats["eval_overlap_rl"], 0)
            self.assertEqual(stats["bad_pattern_hits"], 0)
            self.assertGreaterEqual(stats["unique_synthesis_count"], 1500)
            self.assertGreaterEqual(stats["math_pattern_count"], 25)
            self.assertTrue(43.0 <= stats["replay_pct"] <= 47.0)

            # Spot-check LeakGuard blocks both eval suites directly
            guard = EvalLeakGuardV2()
            self.assertTrue(guard.is_leaked("What does the cow say?"))
            self.assertTrue(guard.is_leaked("set the ring light to solid red"))
            self.assertFalse(guard.is_leaked("What is the capital of Slovakia?"))

    def test_promotion_gate_and_notebook_and_bundle(self) -> None:
        ok, _ = should_promote_stage4(
            {"composite_reward": 0.80},
            {"world_pass_pct": 82.0},
            {"composite_reward": 0.85},
            {"world_pass_pct": 80.5},
        )
        self.assertTrue(ok)

        bad_world, _ = should_promote_stage4(
            {"composite_reward": 0.80},
            {"world_pass_pct": 82.0},
            {"composite_reward": 0.88},
            {"world_pass_pct": 79.0},
        )
        self.assertFalse(bad_world)

        bad_e400, _ = should_promote_stage4(
            {"composite_reward": 0.85},
            {"world_pass_pct": 82.0},
            {"composite_reward": 0.84},
            {"world_pass_pct": 83.0},
        )
        self.assertFalse(bad_e400)

        # Validate notebook JSON and Python cell syntax
        nb_path = Path(__file__).resolve().parent / "biscuit_v2_qwen3_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(nb["cells"]), 7)
        for ci, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=f"cell_{ci}")

        # Validate bundle creation
        with tempfile.TemporaryDirectory() as tmp:
            bpath = build_bundle(Path(tmp) / "test_bundle.tar.gz")
            self.assertTrue(bpath.exists())
            self.assertGreater(bpath.stat().st_size, 50_000)


if __name__ == "__main__":
    unittest.main()
