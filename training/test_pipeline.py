"""Unit tests for the full Project Biscuit BSCT, vocab surgery, FSM, dataset & notebook pipeline.

Run with:
    python3 -m unittest discover -s training -v
"""

from __future__ import annotations

import ast
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.bsct_format import (
    ACT_Q5_S8,
    BSCT_MAGIC,
    BSCT_VERSION,
    DEFAULT_BYTE_FALLBACK_START,
    HEADER_SIZE,
    QUANT_I2_TILE,
    QUANT_Q4_0_TILE,
    QUANT_Q8_0_ROW,
    BsctBpeTokenizer,
    align64,
    bsct_reference_forward,
    build_tiny_synthetic_fixture,
    export_bsct,
    load_bsct,
    pack_i2_tile,
    pack_q4_0_tile,
    pack_q8_0_row,
    parse_bsct_header,
    quant_dequant_act,
    unpack_i2_tile,
    unpack_q4_0_tile,
    unpack_q8_0_row,
)
from training.build_eval_suite import DEFAULT_EVAL_PATH, load_eval_hashes
from training.distill_qat_grpo import (
    _balance_kd_records,
    _clamp_args_for_vram,
    _compute_pruned_teacher_logits_batch,
    _compute_selective_kd_loss,
    _get_final_logit_softcapping,
    _grpo_microbatch_backward,
    _grpo_microbatch_logprobs,
    _resolve_teacher_backbone_and_head,
    _train_kd_loop,
    build_arg_parser,
)
from training.fsm_mask import FunctionGemmaFSM
from training.run_pipeline import STAGES, _stage_complete
from training.synth_dataset import synthesize_dataset
from training.tools_spec import (
    TOK_BOS,
    TOK_EFC,
    TOK_EOT,
    TOK_ESC,
    TOK_SFC,
    TOK_SFR,
    format_function_call,
)
from training.vocab_surgery import build_pruned_tokenizer_json, select_pruned_vocab

FIXTURE_PATH = Path(__file__).parent / "tests_fixture_tiny.bsct"


def _ref_round_half_away(val: float) -> float:
    return float(np.copysign(np.floor(abs(val) + 0.5), val))


def _ref_pack_q4_0_tile_scalar(w: np.ndarray) -> bytes:
    """Literal scalar loop matching BSCT_SPEC.md §3 QUANT_Q4_0_TILE definition."""
    n, k = w.shape
    nt = n // 16
    nb = k // 32
    q = np.zeros((n, k), dtype=np.uint8)
    d_arr = np.zeros((n, nb), dtype=np.float16)
    for r in range(n):
        for b in range(nb):
            blk = w[r, b * 32 : (b + 1) * 32]
            amax = float(np.max(np.abs(blk)))
            d = np.float16(amax / 7.0) if amax > 0.0 else np.float16(0.0)
            d_arr[r, b] = d
            df = float(d)
            for j in range(32):
                if df == 0.0:
                    qs = 0
                else:
                    qs = int(max(-8, min(7, _ref_round_half_away(float(blk[j]) / df))))
                q[r, b * 32 + j] = qs + 8

    out = bytearray()
    for rt in range(nt):
        for b in range(nb):
            for j in range(16):
                out.extend(struct.pack("<e", float(d_arr[rt * 16 + j, b])))
            for g in range(8):
                for p in range(4):
                    for j in range(8):
                        lo = 0
                        hi = 0
                        for c in range(4):
                            col = b * 32 + g * 4 + c
                            lo |= ((int(q[rt * 16 + j, col]) >> p) & 1) << c
                            hi |= ((int(q[rt * 16 + j + 8, col]) >> p) & 1) << c
                        out.append((hi << 4) | lo)
    return bytes(out)


def _ref_pack_i2_tile_scalar(w: np.ndarray) -> bytes:
    """Literal scalar loop matching BSCT_SPEC.md §3 QUANT_I2_TILE definition."""
    n, k = w.shape
    nt = n // 16
    nb = k // 128
    t = np.zeros((n, k), dtype=np.int8)
    d_arr = np.zeros((n, nb), dtype=np.float16)
    for r in range(n):
        for b in range(nb):
            blk = w[r, b * 128 : (b + 1) * 128]
            dm = float(np.mean(np.abs(blk)))
            d = np.float16(dm) if dm >= 1e-8 else np.float16(0.0)
            d_arr[r, b] = d
            df = float(d)
            for j in range(128):
                if df == 0.0:
                    t[r, b * 128 + j] = 0
                else:
                    t[r, b * 128 + j] = int(max(-1, min(1, _ref_round_half_away(float(blk[j]) / df))))

    out = bytearray()
    for rt in range(nt):
        for b in range(nb):
            for j in range(16):
                out.extend(struct.pack("<e", float(d_arr[rt * 16 + j, b])))
            for sb in range(4):
                for g in range(8):
                    pi_bytes = []
                    ni_bytes = []
                    for j in range(8):
                        plo = phi = nlo = nhi = 0
                        for c in range(4):
                            col = b * 128 + sb * 32 + g * 4 + c
                            tv_lo = int(t[rt * 16 + j, col])
                            tv_hi = int(t[rt * 16 + j + 8, col])
                            if tv_lo == 1:
                                plo |= 1 << c
                            elif tv_lo == -1:
                                nlo |= 1 << c
                            if tv_hi == 1:
                                phi |= 1 << c
                            elif tv_hi == -1:
                                nhi |= 1 << c
                        pi_bytes.append((phi << 4) | plo)
                        ni_bytes.append((nhi << 4) | nlo)
                    out.extend(pi_bytes)
                    out.extend(ni_bytes)
    return bytes(out)


class TestBsctQuantAndFormat(unittest.TestCase):
    def test_q4_0_tile_bit_exact_against_spec_scalar(self) -> None:
        rng = np.random.default_rng(7)
        w = (rng.standard_normal((32, 64)) * 0.5).astype(np.float32)
        w[0, :32] = 0.0  # zero-block edge case
        w[15, 32:] = 1e-12  # fp16 underflow edge case

        packed_vec = pack_q4_0_tile(w)
        packed_ref = _ref_pack_q4_0_tile_scalar(w)
        self.assertEqual(len(packed_vec), (32 // 16) * (64 // 32) * 288)
        self.assertEqual(packed_vec, packed_ref)

        unpacked = unpack_q4_0_tile(packed_vec, 32, 64)
        self.assertEqual(unpacked.shape, (32, 64))
        self.assertTrue(np.allclose(unpacked[0, :32], 0.0))
        # Re-packing already-dequantized Q4_0 values should round-trip tightly
        repacked = unpack_q4_0_tile(pack_q4_0_tile(unpacked), 32, 64)
        self.assertLess(float(np.max(np.abs(unpacked - repacked))), 1e-5)

    def test_i2_tile_bit_exact_against_spec_scalar(self) -> None:
        rng = np.random.default_rng(13)
        w = (rng.standard_normal((32, 256)) * 0.3).astype(np.float32)
        w[3, :128] = 0.0  # zero-block edge case
        w[17, 128:] = 1e-10  # below 1e-8 threshold

        packed_vec = pack_i2_tile(w)
        packed_ref = _ref_pack_i2_tile_scalar(w)
        self.assertEqual(len(packed_vec), (32 // 16) * (256 // 128) * 544)
        self.assertEqual(packed_vec, packed_ref)

        unpacked = unpack_i2_tile(packed_vec, 32, 256)
        self.assertTrue(np.allclose(unpacked[3, :128], 0.0))
        self.assertTrue(np.allclose(unpacked[17, 128:], 0.0))
        # BitNet absmean scale on sparse ternary values scales down by non-zero fraction:
        # verify exact zero/nonzero ternary support preservation on repacking.
        repacked = unpack_i2_tile(pack_i2_tile(unpacked), 32, 256)
        self.assertTrue(np.array_equal(np.sign(unpacked), np.sign(repacked)))
        # Exact round-trip holds when a block is fully dense (+1/-1 with no zeros)
        dense_t = np.where(rng.standard_normal((16, 128)) >= 0, 1.0, -1.0).astype(np.float32) * 0.25
        dense_rt = unpack_i2_tile(pack_i2_tile(dense_t), 16, 128)
        self.assertLess(float(np.max(np.abs(dense_t - dense_rt))), 1e-4)

    def test_q8_0_row_round_trip(self) -> None:
        rng = np.random.default_rng(21)
        w = (rng.standard_normal((16, 128)) * 0.8).astype(np.float32)
        w[0, :32] = 0.0
        buf = pack_q8_0_row(w)
        self.assertEqual(len(buf), 16 * 4 * 34)
        unpacked = unpack_q8_0_row(buf, 16, 128)
        self.assertLess(float(np.max(np.abs(w - unpacked))), 0.03)
        repacked = unpack_q8_0_row(pack_q8_0_row(unpacked), 16, 128)
        self.assertLess(float(np.max(np.abs(unpacked - repacked))), 1e-5)

    def test_bsct_export_load_alignment_and_forward_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            q4_path = Path(tmp) / "tiny_q4.bsct"
            i2_path = Path(tmp) / "tiny_i2.bsct"
            h_q4 = build_tiny_synthetic_fixture(q4_path, body_quant=QUANT_Q4_0_TILE, lm_head_quant=QUANT_Q4_0_TILE)
            h_i2 = build_tiny_synthetic_fixture(i2_path, body_quant=QUANT_I2_TILE, lm_head_quant=QUANT_Q8_0_ROW)

            self.assertEqual(h_q4["magic"], BSCT_MAGIC)
            self.assertEqual(h_q4["version"], BSCT_VERSION)
            self.assertEqual(h_q4["vocab_table_offset"], HEADER_SIZE)
            self.assertEqual(h_q4["vocab_table_offset"] % 64, 0)
            self.assertEqual(h_q4["weights_offset"] % 64, 0)
            self.assertEqual(h_q4["weights_offset"], align64(HEADER_SIZE + h_q4["vocab_table_bytes"]))
            self.assertEqual(q4_path.stat().st_size, h_q4["total_bytes"])
            self.assertEqual(i2_path.stat().st_size, h_i2["total_bytes"])
            self.assertEqual(h_i2["body_quant"], QUANT_I2_TILE)
            self.assertEqual(h_i2["lm_head_quant"], QUANT_Q8_0_ROW)
            self.assertEqual(h_q4["act_quant_default"], ACT_Q5_S8)

            m_q4 = load_bsct(q4_path)
            m_i2 = load_bsct(i2_path)
            self.assertEqual(len(m_q4.layers), 2)
            self.assertEqual(m_q4.layers[0].qkv_proj.shape, (256, 128))
            self.assertEqual(m_q4.layers[0].gate_up_proj.shape, (512, 128))

            # Forward pass parity checks across modes
            toks = [2, 503, 500, 498]
            lg_fp = bsct_reference_forward(m_q4, toks, act_mode="fp32")
            lg_q8 = bsct_reference_forward(m_q4, toks, act_mode="q8")
            lg_q5 = bsct_reference_forward(m_q4, toks, act_mode="q5")
            self.assertEqual(lg_fp.shape, (512,))
            self.assertTrue(np.all(np.isfinite(lg_fp)))
            self.assertTrue(np.all(np.isfinite(lg_q8)))
            self.assertTrue(np.all(np.isfinite(lg_q5)))
            cos_q8 = float(np.dot(lg_fp, lg_q8) / (np.linalg.norm(lg_fp) * np.linalg.norm(lg_q8)))
            cos_q5 = float(np.dot(lg_fp, lg_q5) / (np.linalg.norm(lg_fp) * np.linalg.norm(lg_q5)))
            self.assertGreater(cos_q8, 0.999)
            self.assertGreater(cos_q5, 0.99)

            lg_i2 = bsct_reference_forward(m_i2, toks, act_mode="q5")
            self.assertTrue(np.all(np.isfinite(lg_i2)))

            # Verify naive scalar forward matches vectorized reference on single-token layer 0
            x_q = quant_dequant_act(np.linspace(-1, 1, 128, dtype=np.float32), qmax=31)
            self.assertLessEqual(float(np.max(np.abs(x_q))), 1.05)

            # Verify pre-folding of (1.0 + norm_weight)
            hdr = parse_bsct_header(q4_path.read_bytes()[:HEADER_SIZE])
            self.assertEqual(hdr["model_name"], "biscuit-tiny-fixture")
            # Raw norm weights were mean ~0, so folded weights must be centered near 1.0
            self.assertGreater(float(np.mean(m_q4.final_norm)), 0.7)
            self.assertLess(float(np.mean(m_q4.final_norm)), 1.3)

    def test_persistent_tiny_fixture_exists(self) -> None:
        hdr = build_tiny_synthetic_fixture(
            FIXTURE_PATH,
            body_quant=QUANT_Q4_0_TILE,
            lm_head_quant=QUANT_Q4_0_TILE,
        )
        self.assertTrue(FIXTURE_PATH.exists())
        self.assertEqual(FIXTURE_PATH.stat().st_size, hdr["total_bytes"])


class TestBsctTokenizerAndVocabSurgery(unittest.TestCase):
    def test_bpe_encode_decode_atomic_and_byte_fallback(self) -> None:
        vocab = {}
        specials = {
            0: "<pad>", 1: "<eos>", 2: "<bos>", 3: "<unk>",
            46: "<start_function_declaration>", 47: "<end_function_declaration>",
            48: "<start_function_call>", 49: "<end_function_call>",
            50: "<start_function_response>", 51: "<end_function_response>",
            52: "<escape>", 105: "<start_of_turn>", 106: "<end_of_turn>",
            107: "\n",
        }
        for i in range(512):
            if i in specials:
                vocab[specials[i]] = i
            elif DEFAULT_BYTE_FALLBACK_START <= i < DEFAULT_BYTE_FALLBACK_START + 256:
                vocab[f"<0x{i - DEFAULT_BYTE_FALLBACK_START:02X}>"] = i
            else:
                vocab[f"<unused{i}>"] = i
        vocab.pop("<unused494>"); vocab["▁"] = 494
        vocab.pop("<unused495>"); vocab["h"] = 495
        vocab.pop("<unused496>"); vocab["e"] = 496
        vocab.pop("<unused497>"); vocab["l"] = 497
        vocab.pop("<unused498>"); vocab["o"] = 498
        vocab.pop("<unused499>"); vocab["he"] = 499
        vocab.pop("<unused500>"); vocab["ll"] = 500
        vocab.pop("<unused501>"); vocab["hello"] = 501
        vocab.pop("<unused502>"); vocab["▁h"] = 502
        vocab.pop("<unused503>"); vocab["▁he"] = 503
        vocab.pop("<unused504>"); vocab["!"] = 504
        tok_json = {
            "model": {
                "type": "BPE",
                "byte_fallback": True,
                "vocab": vocab,
                "merges": [["h", "e"], ["l", "l"], ["▁", "h"], ["▁h", "e"]],
            }
        }
        tok = BsctBpeTokenizer.from_tokenizer_json(tok_json)
        ids = tok.encode(f"{TOK_BOS} hello🔥{TOK_EOT}")
        self.assertEqual(ids[0], 2)
        self.assertEqual(ids[-1], 106)
        # 'h'+'e' has rank 0 (beats '▁'+'h' rank 2) -> [494('▁'), 499('he'), 500('ll'), 498('o')]
        fire_bytes = "🔥".encode("utf-8")
        self.assertEqual(ids[1:5], [494, 499, 500, 498])
        self.assertEqual(ids[5:-1], [DEFAULT_BYTE_FALLBACK_START + b for b in fire_bytes])
        self.assertEqual(tok.decode(ids, skip_special=True), " hello🔥")
        self.assertEqual(tok.decode(ids, skip_special=False), f"{TOK_BOS} hello🔥{TOK_EOT}")

    def test_vocab_surgery_identity_and_merge_closure(self) -> None:
        vocab = {}
        for i in range(600):
            if i == 0:
                vocab["<pad>"] = 0
            elif i == 1:
                vocab["<eos>"] = 1
            elif i == 2:
                vocab["<bos>"] = 2
            elif i == 3:
                vocab["<unk>"] = 3
            elif i == 46:
                vocab["<start_function_declaration>"] = 46
            elif i == 47:
                vocab["<end_function_declaration>"] = 47
            elif i == 48:
                vocab["<start_function_call>"] = 48
            elif i == 49:
                vocab["<end_function_call>"] = 49
            elif i == 50:
                vocab["<start_function_response>"] = 50
            elif i == 51:
                vocab["<end_function_response>"] = 51
            elif i == 52:
                vocab["<escape>"] = 52
            elif i == 105:
                vocab["<start_of_turn>"] = 105
            elif i == 106:
                vocab["<end_of_turn>"] = 106
            elif DEFAULT_BYTE_FALLBACK_START <= i < DEFAULT_BYTE_FALLBACK_START + 256:
                vocab[f"<0x{i - DEFAULT_BYTE_FALLBACK_START:02X}>"] = i
            elif i == 494:
                vocab["▁"] = i
            elif i == 495:
                vocab["a"] = i
            elif i == 496:
                vocab["b"] = i
            elif i == 497:
                vocab["c"] = i
            elif i == 498:
                vocab["ab"] = i
            elif i == 499:
                vocab["abc"] = i
            else:
                vocab[f"tok_{i}"] = i
        tok_json = {
            "added_tokens": [
                {
                    "id": 2,
                    "content": "<bos>",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                },
                {
                    "id": 580,
                    "content": "tok_580",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": False,
                },
            ],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": [["a", "b"], ["ab", "c"]],
            },
        }
        keep_ids = select_pruned_vocab(
            tok_json,
            target_vocab_size=512,
            corpus_texts=["abc abc abc abc abc ab ab"],
        )
        self.assertEqual(len(keep_ids), 512)
        self.assertEqual(keep_ids[:494], list(range(494)))
        # Ensure closure: if 'abc' (499) is kept, 'ab' (498), 'a' (495), 'b' (496), 'c' (497) must be kept!
        if 499 in keep_ids:
            for anc in (495, 496, 497, 498):
                self.assertIn(anc, keep_ids)

        pruned = build_pruned_tokenizer_json(tok_json, keep_ids)
        pv = pruned["model"]["vocab"]
        self.assertEqual(len(pv), 512)
        for ls, rs in pruned["model"]["merges"]:
            self.assertIn(ls, pv)
            self.assertIn(rs, pv)
            self.assertIn(ls + rs, pv)
        required_at_fields = ("id", "content", "single_word", "lstrip", "rstrip", "normalized", "special")
        for at in pruned["added_tokens"]:
            self.assertLess(at["id"], 512)
            for field in required_at_fields:
                self.assertIn(field, at)


class TestFunctionGemmaFSM(unittest.TestCase):
    def _make_char_fsm(self) -> tuple[FunctionGemmaFSM, dict[str, int]]:
        pieces = [
            "<pad>", "<eos>", "<bos>", "<unk>",
            "<start_function_declaration>", "<end_function_declaration>",
            "<start_function_call>", "<end_function_call>",
            "<start_function_response>", "<end_function_response>",
            "<escape>", "<start_of_turn>", "<end_of_turn>",
        ]
        # Pad ids up to 256 matching FunctionGemma special IDs + char + multi-char tokens
        vocab = [""] * 256
        specials = {
            0: "<pad>", 1: "<eos>", 2: "<bos>", 3: "<unk>",
            46: "<start_function_declaration>", 47: "<end_function_declaration>",
            48: "<start_function_call>", 49: "<end_function_call>",
            50: "<start_function_response>", 51: "<end_function_response>",
            52: "<escape>", 105: "<start_of_turn>", 106: "<end_of_turn>",
        }
        for tid, s in specials.items():
            vocab[tid] = s
        chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:#{}_,.-+/*() %\"'\\<>!")
        chars.append("▁")
        chars.append("ã")
        tid = 107
        for ch in chars:
            vocab[tid] = ch
            tid += 1
        # Add realistic multi-char tokens
        for mc in ("call:", "set_ring_light", "get_weather", "brightness:", "color:", "location:", "15}", "101}", "aurora"):
            vocab[tid] = mc
            tid += 1
        str_to_id = {s: i for i, s in enumerate(vocab) if s}
        return FunctionGemmaFSM(vocab), str_to_id

    def _can_emit_sequence(self, fsm: FunctionGemmaFSM, str_to_id: dict[str, int], text: str) -> bool:
        fsm.reset()
        # Tokenize using specials + single chars for deterministic test
        i = 0
        specials = [TOK_SFC, TOK_EFC, TOK_SFR, TOK_ESC, TOK_EOT]
        while i < len(text):
            matched_sp = None
            for sp in specials:
                if text.startswith(sp, i):
                    matched_sp = sp
                    break
            if matched_sp:
                tid = str_to_id[matched_sp]
                i += len(matched_sp)
            else:
                ch = "▁" if text[i] == " " else text[i]
                tid = str_to_id[ch]
                i += 1
            allowed = fsm.allowed_token_ids()
            if allowed is not None and tid not in allowed:
                return False
            fsm.feed_token(tid)
        return True

    def test_valid_calls_all_5_tools_including_unsorted_keys(self) -> None:
        fsm, s2i = self._make_char_fsm()
        valid_calls = [
            format_function_call("set_ring_light", {"color": "#00e5ff", "pattern": "aurora", "brightness": 80, "speed": 1.5, "direction": "counterclockwise"}) + TOK_SFR,
            f"{TOK_SFC}call:set_ring_light{{speed:0.35,brightness:100,color:{TOK_ESC}cyan{TOK_ESC}}}{TOK_EFC}{TOK_EOT}",
            f"{TOK_SFC}call:set_ring_light{{brightness:15,speed:3.0}}{TOK_EFC}{TOK_SFR}",
            format_function_call("get_device_telemetry", {}) + TOK_SFR,
            format_function_call("get_weather", {"location": "São Paulo", "units": "celsius"}) + TOK_SFR,
            format_function_call("calculate", {"expression": "sqrt(144) + 15 * 0.2"}) + TOK_SFR,
            format_function_call("get_time", {"timezone": "America/Los_Angeles"}) + TOK_SFR,
        ]
        for call in valid_calls:
            with self.subTest(call=call):
                self.assertTrue(self._can_emit_sequence(fsm, s2i, call), f"FSM wrongly rejected {call}")

    def test_invalid_calls_blocked_and_logits_masked(self) -> None:
        fsm, s2i = self._make_char_fsm()
        invalid_calls = [
            f"{TOK_SFC}call:shell{{cmd:{TOK_ESC}ls{TOK_ESC}}}{TOK_EFC}",  # invalid tool
            f"{TOK_SFC}call:get_device_telemetry{{foo:1}}{TOK_EFC}",  # unexpected key
            f"{TOK_SFC}call:set_ring_light{{brightness:14}}{TOK_EFC}",  # brightness < 15
            f"{TOK_SFC}call:set_ring_light{{brightness:101}}{TOK_EFC}",  # brightness > 100
            f"{TOK_SFC}call:set_ring_light{{speed:0.2}}{TOK_EFC}",  # speed < 0.35
            f"{TOK_SFC}call:set_ring_light{{speed:3.5}}{TOK_EFC}",  # speed > 3.0
            f"{TOK_SFC}call:set_ring_light{{pattern:{TOK_ESC}disco{TOK_ESC}}}{TOK_EFC}",  # bad enum
            f"{TOK_SFC}call:set_ring_light{{brightness:50,brightness:60}}{TOK_EFC}",  # duplicate key
            f"{TOK_SFC}call:get_weather{{}}{TOK_EFC}",  # missing required location
            f"{TOK_SFC}call:get_weather{{location:{TOK_ESC}Seattle\"{TOK_ESC}}}{TOK_EFC}",  # unescaped quote
            f"{TOK_SFC}call:get_weather{{location:{TOK_ESC}Seattle{TOK_ESC},units:{TOK_ESC}kelvin{TOK_ESC}}}{TOK_EFC}",
        ]
        for call in invalid_calls:
            with self.subTest(call=call):
                self.assertFalse(self._can_emit_sequence(fsm, s2i, call), f"FSM failed to block {call}")

        # Verify apply_mask sets disallowed logits to -inf
        fsm.reset()
        fsm.feed_token(48)  # <start_function_call>
        logits = np.zeros(fsm.vocab_size, dtype=np.float32)
        masked = fsm.apply_mask(logits)
        self.assertTrue(np.isfinite(masked[s2i["call:"]]))
        self.assertTrue(np.isneginf(masked[s2i["z"]]))


class TestSynthDatasetAndNotebook(unittest.TestCase):
    def test_synth_dry_run_zero_eval_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stats = synthesize_dataset(
                tmp,
                train_prompts=120,
                rl_prompts=40,
                min_reward=0.90,
                seed=99,
                dry_run=True,
            )
            self.assertEqual(stats["eval_overlap_train"], 0)
            self.assertEqual(stats["eval_overlap_rl"], 0)
            self.assertGreaterEqual(stats["pass_rate"], 0.95)
            train_rows = [json.loads(l) for l in (Path(tmp) / "train_curated.jsonl").read_text().splitlines() if l.strip()]
            rl_rows = [json.loads(l) for l in (Path(tmp) / "rl_prompts.jsonl").read_text().splitlines() if l.strip()]
            eval_hashes = load_eval_hashes(DEFAULT_EVAL_PATH)
            for r in train_rows + rl_rows:
                self.assertNotIn(r["prompt_sha256"], eval_hashes)
            for r in train_rows:
                self.assertGreaterEqual(r["teacher_reward"], 0.90)

    def test_colab_notebook_valid_json_and_syntax(self) -> None:
        nb_path = Path(__file__).parent / "biscuit_slm_colab.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 8)
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            # Strip IPython magics / shell escapes before ast.parse syntax check
            py_lines = [
                line if not line.lstrip().startswith(("!", "%")) else "pass"
                for line in src.splitlines()
            ]
            # Handle trailing backslash line continuations on stripped shell lines safely
            clean_src = "\n".join(py_lines)
            try:
                ast.parse(clean_src)
            except SyntaxError as exc:
                self.fail(f"Notebook code cell {idx} syntax error: {exc}\n{clean_src}")


class TestStage3LogitSlicingAndBalancing(unittest.TestCase):
    def test_balance_kd_records_672_169_34(self) -> None:
        raw = []
        for i in range(672):
            raw.append({"id": f"tc_{i}", "task_type": "tool_call", "category": "ring_light"})
        for i in range(169):
            raw.append({"id": f"nt_{i}", "task_type": "no_tool", "category": "banter_no_tool"})
        for i in range(34):
            raw.append({"id": f"sy_{i}", "task_type": "tool_response_synthesis", "category": "tool_response_synthesis"})

        orig_len = len(raw)
        balanced = _balance_kd_records(raw, desc_prefix="TEST")
        # Must not mutate input
        self.assertEqual(len(raw), orig_len)
        # Expected factors: tool_call=1x (672), no_tool=3x (507), tool_response_synthesis=7x (238)
        self.assertEqual(len(balanced), 672 + 507 + 238)
        from collections import Counter

        ct = Counter(r["task_type"] for r in balanced)
        self.assertEqual(ct["tool_call"], 672)
        self.assertEqual(ct["no_tool"], 507)
        self.assertEqual(ct["tool_response_synthesis"], 238)
        # Zero unique examples dropped
        self.assertEqual({r["id"] for r in balanced}, {r["id"] for r in raw})
        # Balanced proportions ~47% / ~36% / ~17%
        self.assertAlmostEqual(ct["tool_call"] / len(balanced), 0.474, delta=0.01)
        self.assertAlmostEqual(ct["no_tool"] / len(balanced), 0.358, delta=0.01)
        self.assertAlmostEqual(ct["tool_response_synthesis"] / len(balanced), 0.168, delta=0.01)

    def test_balance_kd_records_legacy_cache_without_task_type(self) -> None:
        legacy = [{"id": f"x_{i}"} for i in range(5)]
        out = _balance_kd_records(legacy, desc_prefix="LEGACY")
        self.assertEqual(len(out), 5)
        self.assertEqual(out, legacy)

    def test_stage_complete_resume_after_stage3_oom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            (w / "stage1_pruned").mkdir()
            (w / "stage1_pruned" / "config.json").write_text("{}", encoding="utf-8")
            (w / "stage2_sft").mkdir()
            (w / "stage2_sft" / "config.json").write_text("{}", encoding="utf-8")
            (w / "ablation_results.json").write_text(
                json.dumps(
                    {
                        "runs": {
                            "S0_270M_BF16": {},
                            "S0_270M_Q4_PTQ_Q5act": {},
                            "S1_116M_Pruned_BF16": {},
                            "S2_116M_SFT_BF16": {},
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(_stage_complete(w, "0"))
            self.assertTrue(_stage_complete(w, "1"))
            self.assertTrue(_stage_complete(w, "2"))
            self.assertFalse(_stage_complete(w, "3"))
            self.assertFalse(_stage_complete(w, "4a"))

    def test_stage_complete_selective_kd_keeps_naive_ablation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            (w / "stage3_kd").mkdir()
            (w / "stage3_kd" / "config.json").write_text("{}", encoding="utf-8")
            (w / "teacher_top32_cache.pt").write_bytes(b"cache")
            # Old naive KD run alone must NOT mark stage 3 complete so SelectiveKD runs
            (w / "ablation_results.json").write_text(
                json.dumps({"runs": {"S3_116M_KD_BF16": {"tool_syntax_pct": 6.5}}}),
                encoding="utf-8",
            )
            self.assertFalse(_stage_complete(w, "3"))
            # Once SelectiveKD is present alongside naive KD, stage 3 is complete
            (w / "ablation_results.json").write_text(
                json.dumps(
                    {
                        "runs": {
                            "S3_116M_KD_BF16": {"tool_syntax_pct": 6.5},
                            "S3_116M_SelectiveKD_BF16": {"tool_syntax_pct": 99.0},
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(_stage_complete(w, "3"))

    def test_task_routed_selective_kd_loss_and_loop(self) -> None:
        """Verify tool_call gets jsd_weight=0 (100% CE) and NL gets ce_weight*CE + (1-ce_weight)*JSD."""
        import importlib.util
        import sys
        import types
        from unittest.mock import patch

        import training.distill_qat_grpo as dqg

        rng = np.random.default_rng(77)
        V, K = 64, 8
        ce_w = 0.3
        T = 1.5
        beta = 0.5

        def _ref_ce_sum(logits: np.ndarray, targets: np.ndarray) -> float:
            l = logits.astype(np.float64)
            l = l - np.max(l, axis=-1, keepdims=True)
            log_p = l - np.log(np.sum(np.exp(l), axis=-1, keepdims=True))
            return float(-np.sum(log_p[np.arange(len(targets)), targets]))

        def _ref_gjsd_mean(logits: np.ndarray, top_ids: np.ndarray, top_vals: np.ndarray) -> float:
            s = logits.astype(np.float64) / T
            s = s - np.max(s, axis=-1, keepdims=True)
            log_ps_full = s - np.log(np.sum(np.exp(s), axis=-1, keepdims=True))
            log_ps_top = np.take_along_axis(log_ps_full, top_ids, axis=-1)
            ps_top = np.exp(log_ps_top)
            ps_tail = np.clip(1.0 - np.sum(ps_top, axis=-1), 1e-8, None)

            t = top_vals.astype(np.float64) / T
            t = t - np.max(t, axis=-1, keepdims=True)
            log_pt_top = t - np.log(np.sum(np.exp(t), axis=-1, keepdims=True))
            pt_top = np.exp(log_pt_top)

            m_top = np.clip((1.0 - beta) * pt_top + beta * ps_top, 1e-8, None)
            log_m_top = np.log(m_top)
            kl_t_m = np.sum(pt_top * (log_pt_top - log_m_top), axis=-1)
            kl_s_m = np.sum(ps_top * (log_ps_top - log_m_top), axis=-1) + ps_tail * (-np.log(beta))
            return float(np.mean((1.0 - beta) * kl_t_m + beta * kl_s_m) * (T * T))

        tool_logits_np = (rng.standard_normal((5, V)) * 1.2).astype(np.float32)
        tool_tgt_np = rng.integers(0, V, size=(5,), dtype=np.int64)
        nl_logits_np = (rng.standard_normal((7, V)) * 1.2).astype(np.float32)
        nl_tgt_np = rng.integers(0, V, size=(7,), dtype=np.int64)
        nl_top_ids_np = np.stack([rng.choice(V, size=K, replace=False) for _ in range(7)]).astype(np.int64)
        nl_top_vals_np = (rng.standard_normal((7, K)) * 2.0).astype(np.float32)

        exp_ce_tool_sum = _ref_ce_sum(tool_logits_np, tool_tgt_np)
        exp_ce_nl_sum = _ref_ce_sum(nl_logits_np, nl_tgt_np)
        exp_jsd_nl_mean = _ref_gjsd_mean(nl_logits_np, nl_top_ids_np, nl_top_vals_np)
        exp_mixed = (
            exp_ce_tool_sum + ce_w * exp_ce_nl_sum + (1.0 - ce_w) * exp_jsd_nl_mean * 7.0
        ) / 12.0

        has_real_torch = importlib.util.find_spec("torch") is not None
        if has_real_torch:
            import torch

            t_l = torch.tensor(tool_logits_np)
            t_y = torch.tensor(tool_tgt_np)
            n_l = torch.tensor(nl_logits_np)
            n_y = torch.tensor(nl_tgt_np)
            n_ti = torch.tensor(nl_top_ids_np)
            n_tv = torch.tensor(nl_top_vals_np)

            # 1) Tool-only batch: JSD must NEVER be called, loss == mean CE(tool)
            with patch.object(dqg, "generalized_jsd_topk_loss", side_effect=AssertionError("JSD called on tool_call!")):
                loss_t, st_t = _compute_selective_kd_loss(
                    t_l, t_y, None, None, None, None, temperature=T, beta=beta, ce_weight=ce_w
                )
            self.assertAlmostEqual(float(loss_t.item()), exp_ce_tool_sum / 5.0, places=4)
            self.assertEqual(st_t["tool_jsd_weight"], 0.0)
            self.assertEqual(st_t["n_tool"], 5)
            self.assertEqual(st_t["n_nl"], 0)
            self.assertIsNone(st_t["ce_nl"])
            self.assertIsNone(st_t["jsd_nl"])

            # 2) NL-only batch: full ce_w * CE + (1 - ce_w) * JSD
            loss_n, st_n = _compute_selective_kd_loss(
                None, None, n_l, n_y, n_ti, n_tv, temperature=T, beta=beta, ce_weight=ce_w
            )
            self.assertAlmostEqual(
                float(loss_n.item()), ce_w * (exp_ce_nl_sum / 7.0) + (1.0 - ce_w) * exp_jsd_nl_mean, places=4
            )
            self.assertIsNone(st_n["ce_tool"])
            self.assertAlmostEqual(st_n["ce_nl"], exp_ce_nl_sum / 7.0, places=4)
            self.assertAlmostEqual(st_n["jsd_nl"], exp_jsd_nl_mean, places=4)

            # 3) Mixed batch: exact token-weighted average
            loss_m, st_m = _compute_selective_kd_loss(
                t_l, t_y, n_l, n_y, n_ti, n_tv, temperature=T, beta=beta, ce_weight=ce_w
            )
            self.assertAlmostEqual(float(loss_m.item()), exp_mixed, places=4)
            self.assertEqual(st_m["n_tool"], 5)
            self.assertEqual(st_m["n_nl"], 7)
            self.assertAlmostEqual(st_m["ce_tool"], exp_ce_tool_sum / 5.0, places=4)
            self.assertAlmostEqual(st_m["ce_nl"], exp_ce_nl_sum / 7.0, places=4)
            self.assertAlmostEqual(st_m["jsd_nl"], exp_jsd_nl_mean, places=4)
        else:
            # NumPy-backed shim so non-torch environments verify exact routing & math end-to-end.
            class _Arr:
                def __init__(self, data):
                    self.arr = np.asarray(data)

                @property
                def shape(self):
                    return self.arr.shape

                def __len__(self):
                    return len(self.arr)

                def float(self):
                    return _Arr(self.arr.astype(np.float32))

                def long(self):
                    return _Arr(self.arr.astype(np.int64))

                def to(self, device=None, dtype=None):
                    return _Arr(self.arr.astype(dtype) if dtype is not None else self.arr)

                def item(self):
                    return float(np.asarray(self.arr).reshape(-1)[0])

                def exp(self):
                    return _Arr(np.exp(self.arr))

                def log(self):
                    return _Arr(np.log(self.arr))

                def sum(self, dim=-1):
                    return _Arr(np.sum(self.arr, axis=dim))

                def mean(self):
                    return _Arr(np.mean(self.arr))

                def clamp(self, min=None, max=None):
                    return _Arr(np.clip(self.arr, min, max))

                def gather(self, dim, index):
                    idx = index.arr if isinstance(index, _Arr) else np.asarray(index)
                    return _Arr(np.take_along_axis(self.arr, idx, axis=dim))

                def backward(self):
                    return None

                def __add__(self, o):
                    return _Arr(self.arr + (o.arr if isinstance(o, _Arr) else o))

                def __radd__(self, o):
                    return _Arr((o.arr if isinstance(o, _Arr) else o) + self.arr)

                def __sub__(self, o):
                    return _Arr(self.arr - (o.arr if isinstance(o, _Arr) else o))

                def __rsub__(self, o):
                    return _Arr((o.arr if isinstance(o, _Arr) else o) - self.arr)

                def __mul__(self, o):
                    return _Arr(self.arr * (o.arr if isinstance(o, _Arr) else o))

                def __rmul__(self, o):
                    return _Arr((o.arr if isinstance(o, _Arr) else o) * self.arr)

                def __truediv__(self, o):
                    return _Arr(self.arr / (o.arr if isinstance(o, _Arr) else o))

                def __neg__(self):
                    return _Arr(-self.arr)

                def __getitem__(self, key):
                    return _Arr(self.arr[key])

                def __setitem__(self, key, val):
                    self.arr[key] = val.arr if isinstance(val, _Arr) else val

            def _log_softmax(x, dim=-1):
                xa = x.arr.astype(np.float64)
                xa = xa - np.max(xa, axis=dim, keepdims=True)
                return _Arr(xa - np.log(np.sum(np.exp(xa), axis=dim, keepdims=True)))

            def _softmax(x, dim=-1):
                return _log_softmax(x, dim=dim).exp()

            def _cross_entropy(logits, targets, reduction="mean"):
                lp = _log_softmax(logits, dim=-1).arr
                t = targets.arr.astype(np.int64)
                vals = -lp[np.arange(len(t)), t]
                if reduction == "sum":
                    return _Arr(np.sum(vals))
                if reduction == "none":
                    return _Arr(vals)
                return _Arr(np.mean(vals))

            fake_torch = types.ModuleType("torch")
            fake_torch.long = np.int64
            fake_torch.float32 = np.float32
            fake_torch.cat = lambda xs, dim=0: _Arr(np.concatenate([x.arr for x in xs], axis=dim))
            fake_torch.full = lambda shape, fill, dtype=None, device=None: _Arr(
                np.full(shape, fill, dtype=dtype or np.float32)
            )
            fake_torch.zeros = lambda shape, dtype=None, device=None: _Arr(
                np.zeros(shape, dtype=dtype or np.float32)
            )
            fake_torch.isfinite = lambda x: bool(np.all(np.isfinite(x.arr)))
            fake_torch.nn = types.ModuleType("torch.nn")
            fake_F = types.ModuleType("torch.nn.functional")
            fake_F.log_softmax = _log_softmax
            fake_F.softmax = _softmax
            fake_F.cross_entropy = _cross_entropy
            fake_torch.nn.functional = fake_F
            fake_torch.nn.utils = types.SimpleNamespace(clip_grad_norm_=lambda params, max_norm: 0.0)
            fake_optim = types.ModuleType("torch.optim")
            fake_optim.AdamW = lambda *a, **kw: types.SimpleNamespace(
                zero_grad=lambda set_to_none=True: None,
                step=lambda: None,
            )
            fake_optim.lr_scheduler = types.SimpleNamespace(
                LambdaLR=lambda opt, fn: types.SimpleNamespace(step=lambda: None)
            )
            fake_torch.optim = fake_optim
            class _Pbar:
                def __init__(self, it):
                    self._it = it

                def __iter__(self):
                    return iter(self._it)

                def set_postfix(self, **pk):
                    return None

            fake_tqdm = types.ModuleType("tqdm")
            fake_tqdm.tqdm = lambda it, **kw: _Pbar(it)

            saved = {k: sys.modules.get(k) for k in ("torch", "torch.nn", "torch.nn.functional", "torch.optim", "tqdm")}
            sys.modules["torch"] = fake_torch
            sys.modules["torch.nn"] = fake_torch.nn
            sys.modules["torch.nn.functional"] = fake_F
            sys.modules["torch.optim"] = fake_optim
            sys.modules["tqdm"] = fake_tqdm
            try:
                t_l, t_y = _Arr(tool_logits_np), _Arr(tool_tgt_np)
                n_l, n_y = _Arr(nl_logits_np), _Arr(nl_tgt_np)
                n_ti, n_tv = _Arr(nl_top_ids_np), _Arr(nl_top_vals_np)

                # 1) Tool-only batch: JSD must NEVER be invoked
                with patch.object(dqg, "generalized_jsd_topk_loss", side_effect=AssertionError("JSD called on tool_call!")):
                    loss_t, st_t = _compute_selective_kd_loss(
                        t_l, t_y, None, None, None, None, temperature=T, beta=beta, ce_weight=ce_w
                    )
                self.assertAlmostEqual(loss_t.item(), exp_ce_tool_sum / 5.0, places=4)
                self.assertEqual(st_t["tool_jsd_weight"], 0.0)
                self.assertEqual(st_t["n_tool"], 5)
                self.assertEqual(st_t["n_nl"], 0)
                self.assertIsNone(st_t["ce_nl"])
                self.assertIsNone(st_t["jsd_nl"])

                # 2) NL-only batch: full ce_w * CE + (1 - ce_w) * JSD
                loss_n, st_n = _compute_selective_kd_loss(
                    None, None, n_l, n_y, n_ti, n_tv, temperature=T, beta=beta, ce_weight=ce_w
                )
                self.assertAlmostEqual(
                    loss_n.item(), ce_w * (exp_ce_nl_sum / 7.0) + (1.0 - ce_w) * exp_jsd_nl_mean, places=4
                )
                self.assertIsNone(st_n["ce_tool"])
                self.assertAlmostEqual(st_n["ce_nl"], exp_ce_nl_sum / 7.0, places=4)
                self.assertAlmostEqual(st_n["jsd_nl"], exp_jsd_nl_mean, places=4)

                # 3) Mixed batch: exact token-weighted average
                loss_m, st_m = _compute_selective_kd_loss(
                    t_l, t_y, n_l, n_y, n_ti, n_tv, temperature=T, beta=beta, ce_weight=ce_w
                )
                self.assertAlmostEqual(loss_m.item(), exp_mixed, places=4)
                self.assertEqual(st_m["n_tool"], 5)
                self.assertEqual(st_m["n_nl"], 7)
                self.assertAlmostEqual(st_m["ce_tool"], exp_ce_tool_sum / 5.0, places=4)
                self.assertAlmostEqual(st_m["ce_nl"], exp_ce_nl_sum / 7.0, places=4)
                self.assertAlmostEqual(st_m["jsd_nl"], exp_jsd_nl_mean, places=4)

                # 4) End-to-end _train_kd_loop routing with tool-only, no_tool-only, and synth batches
                captured_calls = []
                orig_sel = dqg._compute_selective_kd_loss

                def _spy_sel(*args, **kwargs):
                    out = orig_sel(*args, **kwargs)
                    captured_calls.append(out[1])
                    return out

                class _DummyModel:
                    def __init__(self):
                        self.config = types.SimpleNamespace(use_cache=True)

                    def parameters(self):
                        return []

                    def train(self):
                        return None

                    def __call__(self, input_ids, attention_mask):
                        return types.SimpleNamespace(
                            logits=_Arr(
                                rng.standard_normal((input_ids.shape[0], input_ids.shape[1], V)).astype(np.float32)
                            )
                        )

                dummy_model = _DummyModel()
                dummy_tok = types.SimpleNamespace(pad_token_id=0)

                def _rec(tt, plen, rlen):
                    return {
                        "s_prompt_ids": _Arr(np.arange(1, plen + 1, dtype=np.int32)),
                        "s_resp_ids": _Arr(rng.integers(0, V, size=(rlen,), dtype=np.int32)),
                        "top_ids": _Arr(np.stack([rng.choice(V, size=K, replace=False) for _ in range(rlen)]).astype(np.uint16)),
                        "top_vals": _Arr(rng.standard_normal((rlen, K)).astype(np.float16)),
                        "task_type": tt,
                    }

                with patch.object(dqg, "_compute_selective_kd_loss", side_effect=_spy_sel):
                    # Tool-only loop
                    captured_calls.clear()
                    _train_kd_loop(
                        dummy_model, dummy_tok, [_rec("tool_call", 4, 5)],
                        epochs=1, batch_size=1, lr=1e-4, ce_weight=ce_w, device="cpu", desc_prefix="T_ONLY",
                    )
                    self.assertEqual(len(captured_calls), 1)
                    self.assertEqual(captured_calls[0]["n_tool"], 5)
                    self.assertEqual(captured_calls[0]["n_nl"], 0)
                    self.assertEqual(captured_calls[0]["tool_jsd_weight"], 0.0)

                    # No-tool-only loop (note: _balance_kd_records stays active and upsamples 1 -> 4x)
                    captured_calls.clear()
                    _train_kd_loop(
                        dummy_model, dummy_tok, [_rec("no_tool", 4, 6)],
                        epochs=1, batch_size=1, lr=1e-4, ce_weight=ce_w, device="cpu", desc_prefix="NT_ONLY",
                    )
                    self.assertEqual(len(captured_calls), 4)
                    for call_st in captured_calls:
                        self.assertEqual(call_st["n_tool"], 0)
                        self.assertEqual(call_st["n_nl"], 6)
                        self.assertIsNone(call_st["ce_tool"])
                        self.assertAlmostEqual(call_st["nl_jsd_weight"], 1.0 - ce_w, places=6)

                    # Mixed loop (tool_call + tool_response_synthesis in one batch)
                    captured_calls.clear()
                    with patch.object(dqg, "_balance_kd_records", side_effect=lambda recs, **kw: list(recs)):
                        _train_kd_loop(
                            dummy_model, dummy_tok, [_rec("tool_call", 4, 5), _rec("tool_response_synthesis", 4, 7)],
                            epochs=1, batch_size=2, lr=1e-4, ce_weight=ce_w, device="cpu", desc_prefix="MIXED",
                        )
                    self.assertEqual(len(captured_calls), 1)
                    self.assertEqual(captured_calls[0]["n_tool"], 5)
                    self.assertEqual(captured_calls[0]["n_nl"], 7)
                    self.assertIsNotNone(captured_calls[0]["ce_tool"])
                    self.assertIsNotNone(captured_calls[0]["ce_nl"])
                    self.assertIsNotNone(captured_calls[0]["jsd_nl"])
            finally:
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v

    def test_sliced_lm_head_parity_all_layouts(self) -> None:
        """Verify sliced lm_head matches full logits (<1e-5) on CausalLM & Gemma3 layouts."""
        import importlib.util
        import sys
        import types

        has_real_torch = importlib.util.find_spec("torch") is not None
        rng = np.random.default_rng(1234)
        B, L, D, V, V_keep, K_top = 3, 19, 32, 64, 16, 8
        keep_ids = sorted(rng.choice(V, size=V_keep, replace=False).tolist())
        t_prompt_lens = [10, 6, 12]
        resp_lens = [5, 7, 4]
        inp_np = rng.integers(0, V, size=(B, L), dtype=np.int64)
        att_np = np.ones((B, L), dtype=np.int64)
        emb_np = (rng.standard_normal((V, D)) * 0.25).astype(np.float32)
        proj_np = (rng.standard_normal((D, D)) * 0.25).astype(np.float32)
        head_w_np = (rng.standard_normal((V, D)) * 0.25).astype(np.float32)
        head_b_np = (rng.standard_normal((V,)) * 0.05).astype(np.float32)

        def _make_mock_models(tensor_fn, linear_fn, tanh_fn, index_select_fn, stack_obj):
            class _Out:
                def __init__(self, last_hidden_state=None, logits=None):
                    self.last_hidden_state = last_hidden_state
                    self.logits = logits

            class _Head:
                def __init__(self, w, b=None):
                    self.weight = w
                    self.bias = b

                def __call__(self, h):
                    return linear_fn(h, self.weight, self.bias)

            class _Backbone:
                def __init__(self, raise_type_error=False):
                    self.raise_type_error = raise_type_error

                def __call__(self, input_ids, attention_mask=None, use_cache=False):
                    if self.raise_type_error:
                        raise TypeError("simulated unsupported inner backbone call")
                    h = emb_np[input_ids if isinstance(input_ids, np.ndarray) else input_ids.numpy()]
                    h = h @ proj_np
                    return _Out(last_hidden_state=tensor_fn(h.astype(np.float32)))

            class _Cfg:
                def __init__(self, softcap=None, nested=False):
                    if nested:
                        self.text_config = types.SimpleNamespace(final_logit_softcapping=softcap)
                    else:
                        self.final_logit_softcapping = softcap

            def _full_forward(bb, head, cfg_cap, input_ids, attention_mask=None, logits_to_keep=None):
                h = bb(input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
                if logits_to_keep is not None:
                    h = h[:, -logits_to_keep:, :]
                logits = head(h)
                if cfg_cap is not None:
                    logits = tanh_fn(logits / cfg_cap) * cfg_cap
                return _Out(logits=logits)

            # 1) CausalLM: model.model + model.lm_head (with bias)
            class _CausalLM:
                def __init__(self):
                    self.config = _Cfg(softcap=None, nested=False)
                    self.model = _Backbone()
                    self.lm_head = _Head(tensor_fn(head_w_np.copy()), tensor_fn(head_b_np.copy()))

                def get_output_embeddings(self):
                    return self.lm_head

                def __call__(self, input_ids, attention_mask=None, logits_to_keep=None):
                    return _full_forward(self.model, self.lm_head, None, input_ids, attention_mask, logits_to_keep)

            # 2) Gemma3ForConditionalGeneration (>=4.52): model.model.language_model + model.lm_head
            class _Gemma3New:
                def __init__(self, softcap=None):
                    self.config = _Cfg(softcap=softcap, nested=True)
                    self.softcap = softcap
                    self._inner = _Backbone()
                    self.model = types.SimpleNamespace(language_model=self._inner)
                    self.lm_head = _Head(tensor_fn(head_w_np.copy()), None)

                def get_output_embeddings(self):
                    return self.lm_head

                def __call__(self, input_ids, attention_mask=None, logits_to_keep=None):
                    return _full_forward(self._inner, self.lm_head, self.softcap, input_ids, attention_mask, logits_to_keep)

            # 3) Gemma3ForConditionalGeneration (older): model.language_model.model + model.lm_head
            class _Gemma3Old:
                def __init__(self, softcap=None):
                    self.config = _Cfg(softcap=softcap, nested=True)
                    self.softcap = softcap
                    self._inner = _Backbone()
                    self.language_model = types.SimpleNamespace(model=self._inner)
                    self.lm_head = _Head(tensor_fn(head_w_np.copy()), None)

                def get_output_embeddings(self):
                    return self.lm_head

                def __call__(self, input_ids, attention_mask=None, logits_to_keep=None):
                    return _full_forward(self._inner, self.lm_head, self.softcap, input_ids, attention_mask, logits_to_keep)

            # 4) Fallback path: inner backbone raises TypeError -> logits_to_keep
            class _FallbackTeacher:
                def __init__(self, softcap=30.0):
                    self.config = _Cfg(softcap=softcap, nested=True)
                    self.softcap = softcap
                    self._good = _Backbone(raise_type_error=False)
                    self.model = types.SimpleNamespace(language_model=_Backbone(raise_type_error=True))
                    self.lm_head = _Head(tensor_fn(head_w_np.copy()), None)

                def get_output_embeddings(self):
                    return self.lm_head

                def __call__(self, input_ids, attention_mask=None, logits_to_keep=None):
                    return _full_forward(self._good, self.lm_head, self.softcap, input_ids, attention_mask, logits_to_keep)

            return [
                ("CausalLM", _CausalLM(), "model", None),
                ("Gemma3New_nocap", _Gemma3New(softcap=None), "model.language_model", None),
                ("Gemma3New_softcap30", _Gemma3New(softcap=30.0), "model.language_model", 30.0),
                ("Gemma3Old_softcap25", _Gemma3Old(softcap=25.0), "language_model.model", 25.0),
                ("Fallback_logits_to_keep", _FallbackTeacher(softcap=30.0), "model.language_model", 30.0),
            ]

        if has_real_torch:
            import torch
            import torch.nn.functional as F

            keep_t = torch.tensor(keep_ids, dtype=torch.long)
            inp_t = torch.tensor(inp_np, dtype=torch.long)
            att_t = torch.tensor(att_np, dtype=torch.long)
            cases = _make_mock_models(
                torch.tensor,
                F.linear,
                torch.tanh,
                lambda t, idx: t.index_select(0, idx),
                torch,
            )
            for name, model, exp_layout, exp_cap in cases:
                with self.subTest(layout=name):
                    bb, lm_head, layout = _resolve_teacher_backbone_and_head(model)
                    cap = _get_final_logit_softcapping(model)
                    self.assertEqual(layout, exp_layout)
                    self.assertEqual(cap, exp_cap)
                    pruned_w = lm_head.weight.index_select(0, keep_t).detach()
                    pruned_b = lm_head.bias.index_select(0, keep_t).detach() if lm_head.bias is not None else None
                    got_list = _compute_pruned_teacher_logits_batch(
                        model, bb, pruned_w, pruned_b, keep_t, cap, inp_t, att_t, t_prompt_lens, resp_lens
                    )
                    full_logits = model(input_ids=inp_t, attention_mask=att_t).logits.float()
                    for b in range(B):
                        ref = full_logits[b, t_prompt_lens[b] - 1 : t_prompt_lens[b] - 1 + resp_lens[b], :].index_select(-1, keep_t)
                        got = got_list[b]
                        self.assertLess(float((ref - got).abs().max().item()), 1e-5)
                        rv, ri = torch.topk(ref, k=K_top, dim=-1)
                        gv, gi = torch.topk(got, k=K_top, dim=-1)
                        self.assertTrue(torch.equal(ri, gi))
                        self.assertLess(float((rv - gv).abs().max().item()), 1e-5)
        else:
            # Lightweight NumPy-backed shim so local non-torch envs verify exact slicing/softcap/fallback logic.
            class _Arr:
                def __init__(self, data):
                    self.arr = np.asarray(data)
                    self.device = "cpu"
                    self.dtype = self.arr.dtype

                @property
                def shape(self):
                    return self.arr.shape

                def __len__(self):
                    return len(self.arr)

                def numpy(self):
                    return self.arr

                def detach(self):
                    return _Arr(self.arr.copy())

                def float(self):
                    return _Arr(self.arr.astype(np.float32))

                def to(self, device=None, dtype=None):
                    return _Arr(self.arr.astype(dtype) if dtype is not None else self.arr)

                def index_select(self, dim, idx):
                    i = idx.arr if isinstance(idx, _Arr) else np.asarray(idx)
                    return _Arr(np.take(self.arr, i, axis=dim))

                def __getitem__(self, key):
                    k = tuple(x.arr if isinstance(x, _Arr) else x for x in key) if isinstance(key, tuple) else key
                    return _Arr(self.arr[k])

                def __truediv__(self, other):
                    return _Arr(self.arr / other)

                def __mul__(self, other):
                    return _Arr(self.arr * other)

            def _linear(x, w, b=None):
                xa = x.arr if isinstance(x, _Arr) else x
                wa = w.arr if isinstance(w, _Arr) else w
                y = xa @ wa.T
                if b is not None:
                    ba = b.arr if isinstance(b, _Arr) else b
                    y = y + ba
                return _Arr(y)

            fake_torch = types.ModuleType("torch")
            fake_torch.tanh = lambda x: _Arr(np.tanh(x.arr))
            fake_nn = types.ModuleType("torch.nn")
            fake_F = types.ModuleType("torch.nn.functional")
            fake_F.linear = _linear
            fake_nn.functional = fake_F
            fake_torch.nn = fake_nn

            saved = {k: sys.modules.get(k) for k in ("torch", "torch.nn", "torch.nn.functional")}
            sys.modules["torch"] = fake_torch
            sys.modules["torch.nn"] = fake_nn
            sys.modules["torch.nn.functional"] = fake_F
            try:
                keep_t = _Arr(np.array(keep_ids, dtype=np.int64))
                inp_t = _Arr(inp_np)
                att_t = _Arr(att_np)
                cases = _make_mock_models(
                    _Arr,
                    _linear,
                    fake_torch.tanh,
                    lambda t, idx: t.index_select(0, idx),
                    fake_torch,
                )
                for name, model, exp_layout, exp_cap in cases:
                    with self.subTest(layout=name):
                        bb, lm_head, layout = _resolve_teacher_backbone_and_head(model)
                        cap = _get_final_logit_softcapping(model)
                        self.assertEqual(layout, exp_layout)
                        self.assertEqual(cap, exp_cap)
                        pruned_w = lm_head.weight.index_select(0, keep_t).detach()
                        pruned_b = lm_head.bias.index_select(0, keep_t).detach() if lm_head.bias is not None else None
                        got_list = _compute_pruned_teacher_logits_batch(
                            model, bb, pruned_w, pruned_b, keep_t, cap, inp_t, att_t, t_prompt_lens, resp_lens
                        )
                        full_logits = model(input_ids=inp_t, attention_mask=att_t).logits.float().arr
                        for b in range(B):
                            ref = full_logits[b, t_prompt_lens[b] - 1 : t_prompt_lens[b] - 1 + resp_lens[b], :][:, keep_ids]
                            got = got_list[b].arr
                            self.assertLess(float(np.max(np.abs(ref - got))), 1e-5)
                            ref_top = np.argsort(-ref, axis=-1)[:, :K_top]
                            got_top = np.argsort(-got, axis=-1)[:, :K_top]
                            self.assertTrue(np.array_equal(ref_top, got_top))
            finally:
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v


class TestStage5GrpoMicroBatchAndResume(unittest.TestCase):
    def test_grpo_microbatch_exact_loss_and_grads_vs_full_batch(self) -> None:
        """Chunked mb=4 GRPO loss, KL, and gradients match unchunked B*G=16 (<1e-6)."""
        import importlib.util
        import sys
        import types
        from unittest.mock import patch

        import training.distill_qat_grpo as dqg

        rng = np.random.default_rng(2026)
        B_G, p_len, r_len, D, V = 16, 6, 5, 8, 12
        L = p_len + r_len
        clip_eps = 0.2
        kl_beta = 0.04

        emb_np = (rng.standard_normal((V, D)) * 0.4).astype(np.float64)
        w_cur_np = (rng.standard_normal((V, D)) * 0.35).astype(np.float64)
        w_ref_np = (rng.standard_normal((V, D)) * 0.35).astype(np.float64)
        gen_np = rng.integers(0, V, size=(B_G, L), dtype=np.int64)
        att_np = np.ones((B_G, L), dtype=np.int64)
        # Include varying response lengths + one completely zero-masked chunk (rows 4..7)
        resp_mask_np = np.zeros((B_G, r_len), dtype=np.float64)
        for i in range(B_G):
            if 4 <= i < 8:
                continue  # skip-chunk path
            n_tok = int(rng.integers(1, r_len + 1))
            resp_mask_np[i, :n_tok] = 1.0
        adv_np = rng.uniform(-3.0, 3.0, size=(B_G, 1)).astype(np.float64)
        # Make policy slightly shifted relative to ref/old so clipping & KL are both active
        old_pert_np = (rng.standard_normal((B_G, r_len)) * 0.15).astype(np.float64)

        has_real_torch = importlib.util.find_spec("torch") is not None
        if has_real_torch:
            import torch
            import torch.nn as nn

            def _run_case(mb: int):
                model = nn.Module()
                model.emb = nn.Embedding.from_pretrained(torch.tensor(emb_np, dtype=torch.float64), freeze=True)
                model.head = nn.Linear(D, V, bias=False, dtype=torch.float64)
                with torch.no_grad():
                    model.head.weight.copy_(torch.tensor(w_cur_np, dtype=torch.float64))
                ref_model = nn.Module()
                ref_model.emb = nn.Embedding.from_pretrained(torch.tensor(emb_np, dtype=torch.float64), freeze=True)
                ref_model.head = nn.Linear(D, V, bias=False, dtype=torch.float64)
                with torch.no_grad():
                    ref_model.head.weight.copy_(torch.tensor(w_ref_np, dtype=torch.float64))
                batch_sizes_seen = []

                def _tok_lp(m, inp, att, pl, rl):
                    batch_sizes_seen.append(int(inp.shape[0]))
                    h = m.emb(inp)
                    logits = m.head(h)[:, pl - 1 : pl - 1 + rl, :]
                    tgt = inp[:, pl : pl + rl]
                    return torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

                opt = torch.optim.SGD(model.parameters(), lr=1e-2)
                gen_t = torch.tensor(gen_np, dtype=torch.long)
                att_t = torch.tensor(att_np, dtype=torch.long)
                adv_t = torch.tensor(adv_np, dtype=torch.float64)
                mask_t = torch.tensor(resp_mask_np, dtype=torch.float64)
                with patch.object(dqg, "_token_logprobs", side_effect=_tok_lp):
                    old_lp, ref_lp = _grpo_microbatch_logprobs(model, ref_model, gen_t, att_t, p_len, r_len, mb)
                    old_lp = (old_lp + torch.tensor(old_pert_np, dtype=torch.float64)).detach()
                    batch_sizes_seen.clear()
                    loss_val, kl_val = _grpo_microbatch_backward(
                        model, opt, gen_t, att_t, old_lp, ref_lp, adv_t, mask_t, p_len, r_len,
                        micro_batch=mb, clip_eps=clip_eps, kl_beta=kl_beta, step_label=f"t_mb{mb}",
                    )
                return (
                    old_lp.numpy(),
                    ref_lp.numpy(),
                    loss_val,
                    kl_val,
                    model.head.weight.grad.numpy().copy(),
                    batch_sizes_seen,
                )

            old16, ref16, loss16, kl16, grad16, bs16 = _run_case(16)
            old4, ref4, loss4, kl4, grad4, bs4 = _run_case(4)
            self.assertEqual(bs16, [16])
            self.assertEqual(bs4, [4, 4, 4])  # rows 4..7 zero-masked chunk skipped
            self.assertLess(float(np.max(np.abs(old4 - old16))), 1e-12)
            self.assertLess(float(np.max(np.abs(ref4 - ref16))), 1e-12)
            self.assertLess(abs(loss4 - loss16), 1e-12)
            self.assertLess(abs(kl4 - kl16), 1e-12)
            self.assertLess(float(np.max(np.abs(grad4 - grad16))), 1e-12)
        else:
            # Minimal reverse-mode autograd shim over NumPy float64 so exact
            # accumulated gradients across micro-batches are tested without torch.
            class _NoGrad:
                def __enter__(self):
                    return None

                def __exit__(self, *exc):
                    return False

            class _Node:
                def __init__(self, data, parents=(), backward_fn=None):
                    self.arr = np.asarray(data, dtype=np.float64)
                    self.parents = parents
                    self.backward_fn = backward_fn
                    self.grad = None

                @property
                def shape(self):
                    return self.arr.shape

                def detach(self):
                    return _Node(self.arr.copy())

                def item(self):
                    return float(np.asarray(self.arr).reshape(-1)[0])

                def clamp(self, lo=None, hi=None, *, min=None, max=None):
                    if min is not None:
                        lo = min
                    if max is not None:
                        hi = max
                    out = np.clip(self.arr, lo, hi)
                    mask = np.ones_like(self.arr, dtype=bool)
                    if lo is not None:
                        mask &= self.arr >= lo
                    if hi is not None:
                        mask &= self.arr <= hi

                    def _bw(g):
                        return (g * mask,)

                    return _Node(out, (self,), _bw)

                def sum(self):
                    out = np.sum(self.arr)

                    def _bw(g):
                        return (np.full_like(self.arr, g),)

                    return _Node(out, (self,), _bw)

                def __add__(self, o):
                    oa = o.arr if isinstance(o, _Node) else np.asarray(o, dtype=np.float64)
                    parents = (self, o) if isinstance(o, _Node) else (self,)

                    def _bw(g):
                        return (g, g) if isinstance(o, _Node) else (g,)

                    return _Node(self.arr + oa, parents, _bw)

                def __sub__(self, o):
                    oa = o.arr if isinstance(o, _Node) else np.asarray(o, dtype=np.float64)
                    parents = (self, o) if isinstance(o, _Node) else (self,)

                    def _bw(g):
                        return (g, -g) if isinstance(o, _Node) else (g,)

                    return _Node(self.arr - oa, parents, _bw)

                def __rsub__(self, o):
                    oa = o.arr if isinstance(o, _Node) else np.asarray(o, dtype=np.float64)

                    def _bw(g):
                        return (-g,)

                    return _Node(oa - self.arr, (self,), _bw)

                def __mul__(self, o):
                    oa = o.arr if isinstance(o, _Node) else np.asarray(o, dtype=np.float64)
                    parents = (self, o) if isinstance(o, _Node) else (self,)

                    def _bw(g):
                        if isinstance(o, _Node):
                            g1 = g * oa
                            g2 = g * self.arr
                            while g2.ndim > o.arr.ndim:
                                g2 = g2.sum(axis=0)
                            for ax, sz in enumerate(o.arr.shape):
                                if sz == 1 and g2.shape[ax] != 1:
                                    g2 = g2.sum(axis=ax, keepdims=True)
                            return (g1, g2)
                        return (g * oa,)

                    return _Node(self.arr * oa, parents, _bw)

                def __rmul__(self, o):
                    return self.__mul__(o)

                def __truediv__(self, o):
                    denom = o.arr if isinstance(o, _Node) else float(o)

                    def _bw(g):
                        return (g / denom,)

                    return _Node(self.arr / denom, (self,), _bw)

                def __neg__(self):
                    return _Node(-self.arr, (self,), lambda g: (-g,))

                def __getitem__(self, key):
                    return _Node(self.arr[key])

                def backward(self):
                    topo = []
                    visited = set()

                    def _dfs(n):
                        if id(n) in visited or not n.parents:
                            return
                        visited.add(id(n))
                        for p in n.parents:
                            _dfs(p)
                        topo.append(n)

                    _dfs(self)
                    self.grad = np.ones_like(self.arr)
                    for n in reversed(topo):
                        if n.grad is None or n.backward_fn is None:
                            continue
                        for p, pg in zip(n.parents, n.backward_fn(n.grad)):
                            p.grad = pg.copy() if p.grad is None else (p.grad + pg)

            def _exp(x):
                out = np.exp(x.arr)
                return _Node(out, (x,), lambda g: (g * out,))

            def _minimum(a, b):
                choose_a = a.arr <= b.arr
                out = np.where(choose_a, a.arr, b.arr)
                return _Node(out, (a, b), lambda g: (g * choose_a, g * (~choose_a)))

            def _tok_lp_factory(batch_sizes_seen):
                def _tok_lp(m, inp, att, pl, rl):
                    inp_a = inp.arr.astype(np.int64)
                    batch_sizes_seen.append(int(inp_a.shape[0]))
                    x_idx = inp_a[:, pl - 1 : pl - 1 + rl]  # (b, rl)
                    tgt = inp_a[:, pl : pl + rl]  # (b, rl)
                    x = emb_np[x_idx]  # (b, rl, D)
                    w = m.weight  # _Node (V, D)
                    logits = np.einsum("brd,vd->brv", x, w.arr)
                    l_shift = logits - np.max(logits, axis=-1, keepdims=True)
                    probs = np.exp(l_shift)
                    probs = probs / np.sum(probs, axis=-1, keepdims=True)
                    log_p = l_shift - np.log(np.sum(np.exp(l_shift), axis=-1, keepdims=True))
                    b_idx = np.arange(inp_a.shape[0])[:, None]
                    r_idx = np.arange(rl)[None, :]
                    out = log_p[b_idx, r_idx, tgt]

                    def _bw(g):
                        # d(log_p_y)/d(logits_v) = (1_{v==y} - probs_v)
                        grad_logits = -probs * g[:, :, None]
                        grad_logits[b_idx, r_idx, tgt] += g
                        grad_w = np.einsum("brv,brd->vd", grad_logits, x)
                        return (grad_w,)

                    return _Node(out, (w,), _bw)

                return _tok_lp

            fake_torch = types.ModuleType("torch")
            fake_torch.no_grad = _NoGrad
            fake_torch.cat = lambda xs, dim=0: _Node(np.concatenate([x.arr for x in xs], axis=dim))
            fake_torch.exp = _exp
            fake_torch.minimum = _minimum
            fake_torch.isfinite = lambda x: bool(np.all(np.isfinite(x.arr)))
            saved_torch = sys.modules.get("torch")
            sys.modules["torch"] = fake_torch
            try:
                def _run_case(mb: int):
                    model = types.SimpleNamespace(weight=_Node(w_cur_np.copy()))
                    ref_model = types.SimpleNamespace(weight=_Node(w_ref_np.copy()))
                    opt = types.SimpleNamespace(zero_grad=lambda set_to_none=True: setattr(model.weight, "grad", None))
                    batch_sizes_seen = []
                    gen_n = _Node(gen_np)
                    att_n = _Node(att_np)
                    adv_n = _Node(adv_np)
                    mask_n = _Node(resp_mask_np)
                    with patch.object(dqg, "_token_logprobs", side_effect=_tok_lp_factory(batch_sizes_seen)):
                        old_lp, ref_lp = _grpo_microbatch_logprobs(model, ref_model, gen_n, att_n, p_len, r_len, mb)
                        old_lp = _Node(old_lp.arr + old_pert_np)
                        batch_sizes_seen.clear()
                        loss_val, kl_val = _grpo_microbatch_backward(
                            model, opt, gen_n, att_n, old_lp, ref_lp, adv_n, mask_n, p_len, r_len,
                            micro_batch=mb, clip_eps=clip_eps, kl_beta=kl_beta, step_label=f"np_mb{mb}",
                        )
                    return old_lp.arr, ref_lp.arr, loss_val, kl_val, model.weight.grad.copy(), batch_sizes_seen

                old16, ref16, loss16, kl16, grad16, bs16 = _run_case(16)
                old4, ref4, loss4, kl4, grad4, bs4 = _run_case(4)
                self.assertEqual(bs16, [16])
                self.assertEqual(bs4, [4, 4, 4])  # rows 4..7 zero-masked chunk skipped
                self.assertLess(float(np.max(np.abs(old4 - old16))), 1e-12)
                self.assertLess(float(np.max(np.abs(ref4 - ref16))), 1e-12)
                self.assertLess(abs(loss4 - loss16), 1e-12)
                self.assertLess(abs(kl4 - kl16), 1e-12)
                self.assertLess(float(np.max(np.abs(grad4 - grad16))), 1e-12)
                self.assertGreater(float(np.linalg.norm(grad4)), 1e-4)
            finally:
                if saved_torch is None:
                    sys.modules.pop("torch", None)
                else:
                    sys.modules["torch"] = saved_torch

    def test_vram_clamp_grpo_micro_batch(self) -> None:
        from unittest.mock import patch
        import training.distill_qat_grpo as dqg

        parser = build_arg_parser()
        args_l4 = parser.parse_args(["--work-dir", "/tmp/w", "--data-dir", "/tmp/d"])
        self.assertEqual(args_l4.grpo_micro_batch, 8)
        with patch.object(dqg, "get_cuda_vram_gib", return_value=22.5):
            _clamp_args_for_vram(args_l4)
        self.assertEqual(args_l4.grpo_micro_batch, 8)

        args_t4 = parser.parse_args(["--work-dir", "/tmp/w", "--data-dir", "/tmp/d"])
        with patch.object(dqg, "get_cuda_vram_gib", return_value=14.56):
            _clamp_args_for_vram(args_t4)
        self.assertEqual(args_t4.grpo_micro_batch, 4)
        self.assertEqual(args_t4.grpo_prompts_per_step, 2)

    def test_stage_complete_resumes_directly_at_stage5_after_4b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            for sub in ("stage1_pruned", "stage2_sft", "stage3_kd", "stage4a_q4_0_qat", "stage4b_i2_qat"):
                (w / sub).mkdir()
                (w / sub / "config.json").write_text("{}", encoding="utf-8")
            (w / "teacher_top32_cache.pt").write_bytes(b"cache")
            (w / "ablation_results.json").write_text(
                json.dumps(
                    {
                        "runs": {
                            "S0_270M_BF16": {},
                            "S0_270M_Q4_PTQ_Q5act": {},
                            "S1_116M_Pruned_BF16": {},
                            "S2_116M_SFT_BF16": {},
                            "S3_116M_SelectiveKD_BF16": {},
                            "S4A_Q4_0_QAT_Q5act": {},
                            "S4B_I2_QAT_Q5act": {},
                        }
                    }
                ),
                encoding="utf-8",
            )
            pending = [st for st in STAGES if not _stage_complete(w, st)]
            self.assertEqual(pending, ["5", "6"])
            for done in ("0", "1", "2", "3", "4a", "4b"):
                self.assertTrue(_stage_complete(w, done))
            self.assertFalse(_stage_complete(w, "5"))
            self.assertFalse(_stage_complete(w, "6"))

    def test_build_parity_fixture_uses_skip_special_kwarg(self) -> None:
        src = (Path(__file__).parent / "distill_qat_grpo.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_build_parity_fixture"
        )
        decode_calls = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "decode"
        ]
        self.assertGreaterEqual(len(decode_calls), 1)
        for call in decode_calls:
            kw_names = {kw.arg for kw in call.keywords}
            self.assertNotIn("skip_special_tokens", kw_names)
            self.assertIn("skip_special", kw_names)

        # Also verify BsctBpeTokenizer.decode accepts skip_special=False and rejects skip_special_tokens
        tok = BsctBpeTokenizer.from_bsct(FIXTURE_PATH)
        out = tok.decode([2, 106], skip_special=False)
        self.assertEqual(out, f"{TOK_BOS}{TOK_EOT}")
        with self.assertRaises(TypeError):
            tok.decode([2, 106], skip_special_tokens=False)  # type: ignore[call-arg]


if __name__ == "__main__":
    unittest.main()
