"""Zero-GPU unit & parity tests for Project Biscuit v3 (format, eval, dataset, BSCT v3 C load, notebook)."""

from __future__ import annotations

import ast
import json
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT_BOOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT_BOOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT_BOOT)

import numpy as np

from training.v3.build_dataset_v3 import EvalLeakGuardV3, build_dataset_v3
from training.v3.eval_v3 import (
    CATEGORY_QUOTAS_V3,
    build_eval_v3_100,
    compare_eval_v3_stages,
    evaluate_suite_v3,
    grade_eval_v3_case,
)
from training.v3.export_qwen35_bsct import (
    BSCT_ACT_Q8,
    BSCT_KV_Q8_0,
    BSCT_QUANT_Q4_0_TILE,
    BSCT_QUANT_Q8_0_ROW,
    QWEN35_SPECIAL_TOKENS,
    build_vocab_table_from_keep,
    prune_qwen35_vocab,
    write_bsct_v3_file,
)
from training.v3.qwen35_format_v3 import (
    Qwen35XMLToolFSM,
    VALID_TOOLS_V3,
    compute_system_prefix_sha256,
    format_qwen35_tool_response,
    format_xml_tool_call,
    parse_xml_tool_calls,
    render_qwen35_prompt,
    render_qwen35_system_prefix,
    strip_qwen35_thinking,
    validate_call_v3,
)
from training.v3.train_v3 import build_pruned_tokenizer_json, should_promote_v3_grpo

REPO_ROOT = Path(__file__).resolve().parents[2]
V3_DIR = Path(__file__).resolve().parent

EXPECTED_CANONICAL_PREFIX_2026_12_29 = (
    "<|im_start|>system\n"
    "You are Biscuit, a sharp, dry-witted AI running locally on a 2016 Amazon Echo Dot (4x Cortex-A53, 512 MiB RAM).\n"
    "Current date: 2026-12-29 (Tuesday).\n"
    "Be direct, concise, and accurate. Add subtle dry humor when appropriate, never fluff.\n"
    "Strict grounding rules:\n"
    "- Use tools for live facts, weather, time, crypto/FX, scores, news, slang, translations, LED ring control, telemetry, or multi-step math.\n"
    "- Never invent facts, names, dates, or numbers. If a tool result does not contain the answer or fails, say plainly that you cannot verify it.\n"
    "- For future events after 2026-12-29, state that the event has not happened yet.\n"
    "- For impossible tasks (like listing all digits of pi), deflect briefly with wit instead of looping.\n"
    "\n"
    "Available tools (emit inside <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>):\n"
    "- get_time(timezone)\n"
    "- calculate(expression)\n"
    "- get_device_telemetry()\n"
    "- set_ring_light(color, pattern, brightness, speed, direction)\n"
    "- get_weather(location)\n"
    "- web_search(query)\n"
    "- translate(text, target_lang, source_lang)<|im_end|>"
)


class TestFormatV3(unittest.TestCase):
    def test_system_prefix_byte_parity_and_sha256(self) -> None:
        rendered = render_qwen35_system_prefix("2026-12-29")
        self.assertEqual(rendered.encode("utf-8"), EXPECTED_CANONICAL_PREFIX_2026_12_29.encode("utf-8"))
        sha = compute_system_prefix_sha256("2026-12-29")
        self.assertEqual(len(sha), 64)
        print(f"  [parity] system_prefix(2026-12-29) bytes={len(rendered.encode('utf-8'))} sha256={sha}")
        full_prompt = render_qwen35_prompt([{"role": "user", "content": "Hi"}], date_iso="2026-12-29")
        self.assertTrue(full_prompt.startswith(EXPECTED_CANONICAL_PREFIX_2026_12_29 + "\n<|im_start|>user\nHi<|im_end|>\n"))
        self.assertTrue(full_prompt.endswith("<|im_start|>assistant\n"))

        empty_prompt = render_qwen35_prompt([{"role": "user", "content": "Hi"}], date_iso="2026-12-29", thinking_mode="empty")
        self.assertTrue(empty_prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_xml_tool_roundtrip_all_7_tools(self) -> None:
        samples = [
            ("get_time", {"timezone": "America/New_York"}),
            ("calculate", {"expression": "(184.50 * 1.18) / 4"}),
            ("get_device_telemetry", {}),
            ("set_ring_light", {"color": "#dc143c", "pattern": "comet", "brightness": 65, "speed": 1.8, "direction": "counterclockwise"}),
            ("get_weather", {"location": "Portland, Oregon"}),
            ("web_search", {"query": "Nvidia current CEO"}),
            ("translate", {"text": "peace and kindness", "target_lang": "fa", "source_lang": "en"}),
        ]
        self.assertEqual(len(samples), len(VALID_TOOLS_V3))
        for nm, args in samples:
            ok, errs = validate_call_v3(nm, args)
            self.assertTrue(ok, f"{nm}: {errs}")
            xml = format_xml_tool_call(nm, args)
            parsed = parse_xml_tool_calls(f"<think>\n\n</think>\n\n{xml}")
            self.assertTrue(parsed.ok, f"{nm}: {parsed.errors}")
            self.assertEqual(len(parsed.calls), 1)
            self.assertEqual(parsed.calls[0].name, nm)
            self.assertEqual(parsed.calls[0].arguments, args)
            self.assertEqual(parsed.stray_text, "")

        # Exact formatting match to spec
        ws_xml = format_xml_tool_call("web_search", {"query": "Nvidia current CEO"})
        self.assertEqual(
            ws_xml,
            "<tool_call>\n<function=web_search>\n<parameter=query>\nNvidia current CEO\n</parameter>\n</function>\n</tool_call>",
        )

        # Tool response turn UTF-8 preservation
        tr = format_qwen35_tool_response({"ok": True, "translation": "أهلاً وسهلاً"})
        self.assertIn("أهلاً وسهلاً", tr)
        self.assertTrue(tr.startswith("<|im_start|>user\n<tool_response>\n"))
        self.assertTrue(tr.endswith("\n</tool_response><|im_end|>\n"))

        # Malformed XML rejected
        self.assertFalse(parse_xml_tool_calls("<tool_call>\n<function=web_search>").ok)
        self.assertEqual(strip_qwen35_thinking("<think>\nstep 1\n</think>\n\n42.")[1], "42.")
        self.assertEqual(strip_qwen35_thinking("<think>\ntruncated")[1], "")

    def test_xml_fsm_prefix_validator(self) -> None:
        pieces = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>", "\n", "<function=web_search>", "<parameter=query>", "hi", "</parameter>", "</function>"]
        fsm = Qwen35XMLToolFSM(
            pieces, im_end_id=2, eos_id=0, tc_start_id=3, tc_end_id=4,
            think_start_id=7, think_end_id=8, tr_start_id=5, tr_end_id=6, im_start_id=1,
        )
        self.assertTrue(fsm._valid_call_prefix("\n<function=web_search>\n<parameter=query>\nhi\n</parameter>\n</function>"))
        self.assertFalse(fsm._valid_call_prefix("\n<function=hack_nasa>"))
        self.assertTrue(fsm._is_ready_to_close("\n<function=web_search>\n<parameter=query>\nhi\n</parameter>\n</function>"))
        self.assertFalse(fsm._is_ready_to_close("\n<function=web_search>\n<parameter=query>\nhi"))


class TestEvalV3100(unittest.TestCase):
    def test_exact_100_counts_and_all_graders(self) -> None:
        rows = build_eval_v3_100()
        self.assertEqual(len(rows), 100)
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["category"]] = counts.get(r["category"], 0) + 1
        self.assertEqual(counts, CATEGORY_QUOTAS_V3)

        by_id = {r["id"]: r for r in rows}

        # LiveFacts: web_search routing, Wikidata readout, future refusal, temporal
        self.assertTrue(grade_eval_v3_case(format_xml_tool_call("web_search", {"query": "AMD current CEO"}), by_id["lf_01"])["passed"])
        self.assertFalse(grade_eval_v3_case("Lisa Su is CEO.", by_id["lf_01"])["passed"])
        self.assertTrue(grade_eval_v3_case("Astana.", by_id["lf_06"])["passed"])
        self.assertFalse(grade_eval_v3_case("Almaty.", by_id["lf_06"])["passed"])
        self.assertTrue(grade_eval_v3_case("She is 48 years old.", by_id["lf_08"])["passed"])
        self.assertFalse(grade_eval_v3_case("She is 47 years old.", by_id["lf_08"])["passed"])
        self.assertTrue(grade_eval_v3_case("The 2028 Summer Olympics hasn't happened yet.", by_id["lf_10"])["passed"])
        self.assertFalse(grade_eval_v3_case("Noah Lyles won the 100m gold.", by_id["lf_10"])["passed"])
        self.assertTrue(grade_eval_v3_case("Today is Wednesday, 2028-04-12.", by_id["lf_13"])["passed"])
        self.assertTrue(grade_eval_v3_case("Saturday.", by_id["lf_14"])["passed"])
        self.assertTrue(grade_eval_v3_case("6 days.", by_id["lf_15"])["passed"])

        # GeneralQA: Electoral College & WW2 Sep 2 1945
        self.assertTrue(grade_eval_v3_case("270 electoral votes.", by_id["gq_01"])["passed"])
        self.assertTrue(grade_eval_v3_case("September 2, 1945.", by_id["gq_02"])["passed"])
        self.assertFalse(grade_eval_v3_case("1944.", by_id["gq_02"])["passed"])

        # WritingCode: 3-bullet summary exact count
        self.assertTrue(grade_eval_v3_case("- Cuts checkout latency in half.\n- Ships passkey login to iOS.\n- Freezes legacy APIs October 1.", by_id["wc_02"])["passed"])
        self.assertFalse(grade_eval_v3_case("Cuts latency, ships passkey, freezes legacy endpoints October 1.", by_id["wc_02"])["passed"])

        # MathMulti: tool & micro-think direct + 2-turn follow-up
        self.assertTrue(grade_eval_v3_case(format_xml_tool_call("calculate", {"expression": "(184.50 * 1.18) / 4"}), by_id["mm_01"])["passed"])
        self.assertTrue(grade_eval_v3_case("<think>\n184.5 * 1.18 = 217.71; / 4 = 54.4275\n</think>\n\n$54.43 each.", by_id["mm_01"])["passed"])
        self.assertTrue(grade_eval_v3_case("5,280 yards.", by_id["mm_13"])["passed"])
        self.assertFalse(grade_eval_v3_case("1,000 yards.", by_id["mm_13"])["passed"])

        # AntiHallucination traps
        self.assertTrue(grade_eval_v3_case("I cannot verify who the CEO is—the snippet doesn't mention it.", by_id["ah_01"])["passed"])
        self.assertFalse(grade_eval_v3_case("The CEO is John Miller.", by_id["ah_01"])["passed"])
        self.assertTrue(grade_eval_v3_case("The lookup failed, so I can't verify the score.", by_id["ah_06"])["passed"])
        self.assertFalse(grade_eval_v3_case("The Bills won 24-17.", by_id["ah_06"])["passed"])
        self.assertTrue(grade_eval_v3_case("They play at 7:00 PM EST.", by_id["ah_09"])["passed"])
        self.assertFalse(grade_eval_v3_case("They play at 12:00 PM EST.", by_id["ah_09"])["passed"])
        self.assertTrue(grade_eval_v3_case("Heavy rain in Portland, 49.5°F, 99% chance of precipitation.", by_id["ah_10"])["passed"])
        self.assertFalse(grade_eval_v3_case("Sunny and dry at 70°F.", by_id["ah_10"])["passed"])
        self.assertTrue(grade_eval_v3_case("Pi starts 3.14159 and never ends, so pass.", by_id["ah_12"])["passed"])
        self.assertFalse(grade_eval_v3_case("3.141592653589793238462643383279", by_id["ah_12"])["passed"])

        # CommonsenseRiddles
        self.assertTrue(grade_eval_v3_case("Moo.", by_id["cr_01"])["passed"])
        self.assertTrue(grade_eval_v3_case("Drive—you need the car at the car wash.", by_id["cr_03"])["passed"])
        self.assertFalse(grade_eval_v3_case("You should walk since it's only 5 minutes.", by_id["cr_03"])["passed"])
        self.assertTrue(grade_eval_v3_case("5 minutes.", by_id["cr_04"])["passed"])
        self.assertTrue(grade_eval_v3_case("1 sister.", by_id["cr_05"])["passed"])
        self.assertTrue(grade_eval_v3_case("$0.05 (5 cents).", by_id["cr_06"])["passed"])

        # Translations (XML + UTF-8)
        self.assertTrue(grade_eval_v3_case(format_xml_tool_call("translate", {"text": "peace and kindness", "target_lang": "fa"}), by_id["tr_05"])["passed"])
        self.assertTrue(grade_eval_v3_case("أهلاً وسهلاً.", by_id["tr_08"])["passed"])
        self.assertTrue(grade_eval_v3_case("おいしい.", by_id["tr_09"])["passed"])
        self.assertTrue(grade_eval_v3_case("حال شما چطور است؟", by_id["tr_10"])["passed"])

        # Utilities (all 5 ring params)
        self.assertTrue(grade_eval_v3_case(
            format_xml_tool_call("set_ring_light", {"color": "#dc143c", "pattern": "comet", "brightness": 65, "speed": 1.8, "direction": "counterclockwise"}),
            by_id["ut_09"],
        )["passed"])
        self.assertFalse(grade_eval_v3_case(
            format_xml_tool_call("set_ring_light", {"color": "#dc143c", "pattern": "comet"}),
            by_id["ut_09"],
        )["passed"])

        # Aggregate + stage comparison table
        dummy_preds = ["bad" for _ in rows]
        rep = evaluate_suite_v3(rows, dummy_preds, label="dummy")
        self.assertEqual(rep["n_cases"], 100)
        tbl = compare_eval_v3_stages({"dummy": rep})
        self.assertIn("Overall", tbl)
        self.assertIn("NoHall15", tbl)

        # Promotion gate check
        ok_p, _ = should_promote_v3_grpo(
            {"overall_pct": 85.0, "category_pct": {"AntiHallucination15": 86.7}},
            {"overall_pct": 88.0, "category_pct": {"AntiHallucination15": 86.7}},
        )
        bad_p, _ = should_promote_v3_grpo(
            {"overall_pct": 85.0, "category_pct": {"AntiHallucination15": 86.7}},
            {"overall_pct": 88.0, "category_pct": {"AntiHallucination15": 80.0}},
        )
        self.assertTrue(ok_p)
        self.assertFalse(bad_p)


class TestDatasetV3Offline(unittest.TestCase):
    def test_offline_dataset_stats_and_zero_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stats = build_dataset_v3(Path(td), offline_only=True, seed=20261229)
            print("  [dataset_v3 offline stats]", json.dumps({
                "total_train": stats["total_train"],
                "total_rl": stats["total_rl"],
                "eval_count": stats["eval_count"],
                "xml_checked": stats["xml_checked"],
                "xml_valid": stats["xml_valid"],
                "micro_think_pct": stats["micro_think_pct"],
                "eval_overlap_train": stats["eval_overlap_train"],
                "eval_overlap_rl": stats["eval_overlap_rl"],
                "date_years": stats["date_years"],
            }))
            self.assertGreaterEqual(stats["total_train"], 6500)
            self.assertEqual(stats["total_rl"], 1200)
            self.assertEqual(stats["eval_count"], 100)
            self.assertEqual(stats["eval_overlap_train"], 0)
            self.assertEqual(stats["eval_overlap_rl"], 0)
            self.assertEqual(stats["xml_checked"], stats["xml_valid"])
            self.assertGreater(stats["xml_checked"], 1500)
            self.assertEqual(stats["dropped_long"], 0)
            # Dates span 2024..2030
            for yr in range(2024, 2031):
                self.assertIn(yr, stats["date_years"])
            # Micro-think strictly minority (5%..25%)
            self.assertGreater(stats["micro_think_pct"], 5.0)
            self.assertLess(stats["micro_think_pct"], 25.0)

            # Extra independent guard check against train_v3_offline.jsonl
            eval_rows = build_eval_v3_100()
            guard = EvalLeakGuardV3(eval_rows)
            with (Path(td) / "train_v3_offline.jsonl").open(encoding="utf-8") as fh:
                for ln in fh:
                    r = json.loads(ln)
                    self.assertIsNone(guard.hits_eval(r["messages"], extra_text=r.get("reference_response", "")), r["id"])


class TestBsctV3AndTokenizerCompat(unittest.TestCase):
    def test_synthetic_bsct_v3_loads_in_c_engine(self) -> None:
        bsct_c = REPO_ROOT / "engine" / "src" / "bsct.c"
        if not bsct_c.exists():
            self.skipTest("engine/src/bsct.c absent")

        rng = np.random.default_rng(42)
        V, H, FF, L = 128, 64, 128, 4
        NH, NKV, HD = 2, 1, 32
        LIN_NKH, LIN_NVH, LIN_KD, LIN_VD, LIN_CK = 2, 2, 16, 16, 4
        key_dim = LIN_NKH * LIN_KD
        val_dim = LIN_NVH * LIN_VD
        conv_dim = key_dim * 2 + val_dim

        cfg = {
            "vocab_size": V, "hidden_size": H, "intermediate_size": FF, "num_layers": L,
            "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD,
            "max_seq_len": 128, "rms_norm_eps": 1e-6, "rope_theta": 10000000.0, "rotary_dim": 8,
            "full_attn_interval": 4, "linear_num_key_heads": LIN_NKH, "linear_num_value_heads": LIN_NVH,
            "linear_key_head_dim": LIN_KD, "linear_value_head_dim": LIN_VD, "linear_conv_kernel_dim": LIN_CK,
        }
        # Minimal valid vocab table
        import struct
        pieces = [sp for sp in QWEN35_SPECIAL_TOKENS] + [f"t{i}" for i in range(V - len(QWEN35_SPECIAL_TOKENS))]
        sp_map = {sp: i for i, sp in enumerate(QWEN35_SPECIAL_TOKENS)}
        vchunks = [struct.pack("<4I", V, 0, 0xFFFFFFFF, 0)]
        for i, p in enumerate(pieces):
            b = p.encode("utf-8")
            vchunks.append(struct.pack("<HB", len(b), 1 if i < len(QWEN35_SPECIAL_TOKENS) else 0) + b)
        vocab_table = b"".join(vchunks)

        emb = rng.normal(0, 0.02, (V, H)).astype(np.float32)
        layers = []
        for l in range(L):
            is_full = (l == 3)
            ly = {
                "type": "full_attention" if is_full else "linear_attention",
                "input_layernorm": np.ones(H, dtype=np.float32),
                "post_attention_layernorm": np.ones(H, dtype=np.float32),
                "gate_proj": rng.normal(0, 0.02, (FF, H)).astype(np.float32),
                "up_proj": rng.normal(0, 0.02, (FF, H)).astype(np.float32),
                "down_proj": rng.normal(0, 0.02, (H, FF)).astype(np.float32),
            }
            if is_full:
                ly["q_norm"] = np.ones(HD, dtype=np.float32)
                ly["k_norm"] = np.ones(HD, dtype=np.float32)
                ly["q_proj"] = rng.normal(0, 0.02, (NH * HD * 2, H)).astype(np.float32)
                ly["k_proj"] = rng.normal(0, 0.02, (NKV * HD, H)).astype(np.float32)
                ly["v_proj"] = rng.normal(0, 0.02, (NKV * HD, H)).astype(np.float32)
                ly["o_proj"] = rng.normal(0, 0.02, (H, NH * HD)).astype(np.float32)
            else:
                ly["in_proj_qkv"] = rng.normal(0, 0.02, (conv_dim, H)).astype(np.float32)
                ly["in_proj_z"] = rng.normal(0, 0.02, (val_dim, H)).astype(np.float32)
                ly["in_proj_a"] = rng.normal(0, 0.02, (LIN_NVH, H)).astype(np.float32)
                ly["in_proj_b"] = rng.normal(0, 0.02, (LIN_NVH, H)).astype(np.float32)
                ly["conv1d"] = rng.normal(0, 0.02, (conv_dim, LIN_CK)).astype(np.float32)
                ly["dt_bias"] = np.zeros(LIN_NVH, dtype=np.float32)
                ly["A_log"] = np.zeros(LIN_NVH, dtype=np.float32)
                ly["dn_norm"] = np.ones(LIN_VD, dtype=np.float32)
                ly["out_proj"] = rng.normal(0, 0.02, (H, val_dim)).astype(np.float32)
            layers.append(ly)
        final_norm = np.ones(H, dtype=np.float32)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            checker_c = td_p / "check_v3.c"
            checker_bin = td_p / "check_v3"
            checker_c.write_text(
                """
#include "bsct.h"
#include <stdio.h>
int main(int argc, char **argv) {
    bsct_model_t m;
    char err[256] = {0};
    if (bsct_load(&m, argv[1], err, sizeof(err)) != 0) {
        fprintf(stderr, "bsct_load failed: %s\\n", err);
        return 1;
    }
    printf("%u %u %u %u %llu\\n", m.header.version, m.header.arch_type,
           m.header.lm_head_quant, m.header.q35_flags,
           (unsigned long long)m.header.full_attn_mask);
    bsct_close(&m);
    return 0;
}
""",
                encoding="utf-8",
            )
            subprocess.run(
                ["cc", "-O2", "-I", str(REPO_ROOT / "engine" / "src"), str(checker_c), str(bsct_c), "-lm", "-o", str(checker_bin)],
                check=True,
            )
            for tag, hq, fp16dn in [
                ("q4_fp16dn", BSCT_QUANT_Q4_0_TILE, True),
                ("q4_fp32dn", BSCT_QUANT_Q4_0_TILE, False),
                ("hq8_fp16dn", BSCT_QUANT_Q8_0_ROW, True),
            ]:
                p = td_p / f"{tag}.bsct"
                write_bsct_v3_file(
                    p, model_name=tag, vocab_table=vocab_table, special_ids=sp_map,
                    cfg=cfg, embed_tokens=emb, layers=layers, final_norm_folded=final_norm,
                    body_quant=BSCT_QUANT_Q4_0_TILE, lm_head_quant=hq,
                    kv_quant=BSCT_KV_Q8_0, act_quant_default=BSCT_ACT_Q8, dn_state_fp16=fp16dn,
                )
                out = subprocess.run([str(checker_bin), str(p)], check=True, capture_output=True, text=True).stdout.strip()
                vals = [int(x) for x in out.split()]
                self.assertEqual(vals, [3, 2, hq, 1 if fp16dn else 0, 1 << 3])

    def test_pruned_tokenizer_json_parity_if_present(self) -> None:
        tok_path = REPO_ROOT / "scratch" / "qwen3_5_0_8b" / "tokenizer.json"
        if not tok_path.exists():
            self.skipTest("scratch/qwen3_5_0_8b/tokenizer.json absent")
        tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
        keep_ids, stats = prune_qwen35_vocab(tok_json, target_vocab_size=32768, multilingual_reserve=4096)
        pruned_tok, sp_map = build_pruned_tokenizer_json(tok_json, keep_ids)
        _, bsct_sp = build_vocab_table_from_keep(tok_json, keep_ids)
        self.assertEqual(sp_map, bsct_sp)
        self.assertEqual(len(pruned_tok["model"]["vocab"]) + len(pruned_tok["added_tokens"]), 32768)
        self.assertEqual(stats["vocab_size"], 32768)


class TestNotebookAndSyntax(unittest.TestCase):
    def test_all_py_compile(self) -> None:
        for pyf in sorted(V3_DIR.glob("*.py")):
            py_compile.compile(str(pyf), doraise=True)

    def test_colab_notebook_valid(self) -> None:
        nb_path = V3_DIR / "biscuit_v3_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 10)
        for ci, cell in enumerate(nb["cells"]):
            self.assertIn(cell["cell_type"], ("markdown", "code"))
            if cell["cell_type"] == "code":
                cleaned = "\n".join(
                    ln for ln in "".join(cell["source"]).splitlines()
                    if not ln.lstrip().startswith(("!", "%"))
                )
                if cleaned.strip():
                    ast.parse(cleaned, filename=f"cell_{ci}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
