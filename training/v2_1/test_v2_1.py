"""Zero-GPU unit tests for Project Biscuit v2.1 (format, BSCT, data, eval, trainer)."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.v2.bsct_v2 import BSCT_V2_HEADER_SIZE, parse_bsct_v2_header
from training.v2_1.bsct_v2_1 import (
    BSCT_TQF_PER_TENSOR_Q8,
    MIXED_EXT_OFFSET,
    MIXED_EXT_STRUCT,
    bsct_v2_1_reference_forward,
    build_tiny_qwen3_v2_1_fixture,
    estimate_qwen3_474m_sizes,
    load_bsct_v2_1,
    parse_mixed_ext,
    parse_per_tensor_q8_ext,
)
from training.v2_1.build_dataset_v2_1 import build_datasets_v2_1
from training.v2_1.eval_v2_1 import (
    V2_1_GATE_TARGETS,
    build_absurd_deflect_30,
    build_commonsense_50,
    build_search_calib_50,
    build_tool_eval_60,
    check_v2_1_gates,
    grade_absurd_deflect_case,
    grade_commonsense_case,
    grade_search_calib_case,
    grade_tool_eval_case,
)
from training.v2_1.qwen3_format_v2_1 import (
    ENGINE_MAIN_C_SYSTEM_PREFIX_V2_1,
    VALID_TOOLS_V2_1,
    estimate_qwen3_tokens,
    execute_tool_v2_1,
    parse_qwen3_tool_calls,
    render_qwen3_v2_1_system_block,
    validate_call_v2_1,
)
from training.v2_1.train_v2_1 import select_sft_mode, should_promote_v2_1_grpo


def _extract_c_qwen3_prefix(main_c_path: Path) -> str:
    src = main_c_path.read_text(encoding="utf-8")
    m = re.search(
        r"static const char \*DEFAULT_QWEN3_SYSTEM_PREFIX =\s*(.*?)\";\s*\n",
        src,
        flags=re.DOTALL,
    )
    if not m:
        raise AssertionError("DEFAULT_QWEN3_SYSTEM_PREFIX not found in main.c")
    parts = re.findall(r'"((?:\\.|[^"\\])*)"', m.group(1) + '"')
    return "".join(ast.literal_eval(f'"{p}"') for p in parts)


class TestFormatV21(unittest.TestCase):
    def test_system_prefix_has_all_six_tools(self) -> None:
        blk = render_qwen3_v2_1_system_block()
        self.assertEqual(blk, ENGINE_MAIN_C_SYSTEM_PREFIX_V2_1)
        self.assertLessEqual(estimate_qwen3_tokens(blk), 290)
        for tool in VALID_TOOLS_V2_1:
            self.assertIn(f'"name":"{tool}"', blk)
        self.assertEqual(len(VALID_TOOLS_V2_1), 6)
        main_c = Path(__file__).resolve().parents[2] / "engine" / "src" / "main.c"
        if main_c.exists():
            self.assertEqual(blk.encode("utf-8"), _extract_c_qwen3_prefix(main_c).encode("utf-8"))

    def test_web_search_validation_and_exec(self) -> None:
        ok, errs = validate_call_v2_1("web_search", {"query": "latest Python release"})
        self.assertTrue(ok, errs)
        ok_bad, _ = validate_call_v2_1("web_search", {"query": ""})
        self.assertFalse(ok_bad)
        res = execute_tool_v2_1("web_search", {"query": "test query"})
        self.assertEqual(res["results"], [])


class TestBsctV21MixedPrecision(unittest.TestCase):
    def test_size_estimates_fit_468_mib(self) -> None:
        est = estimate_qwen3_474m_sizes()
        self.assertTrue(est["q4_0"]["fits_468_mib"])
        self.assertTrue(est["headq8"]["fits_468_mib"])
        self.assertTrue(est["mixed"]["fits_468_mib"])
        self.assertGreater(est["mixed"]["file_mib"], 300.0)
        self.assertLess(est["mixed"]["file_mib"], 325.0)
        self.assertEqual(est["mixed"]["q8_layers"], [0, 1, 2, 25, 26, 27])

    def test_roundtrip_all_three_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for prof in ("q4_0", "headq8", "mixed"):
                out = Path(td) / f"tiny_{prof}.bsct"
                hdr, _, _ = build_tiny_qwen3_v2_1_fixture(out, profile=prof, num_layers=4)
                raw = out.read_bytes()
                self.assertEqual(len(raw), hdr["total_bytes"])
                self.assertEqual(len(raw[:BSCT_V2_HEADER_SIZE]), 512)
                parsed = parse_bsct_v2_header(raw[:512])
                self.assertEqual(parsed["version"], 2)
                if prof == "mixed":
                    expected_mask = (1 << 0) | (1 << 3)
                    flags, qkv_m, o_m, gu_m, down_m = MIXED_EXT_STRUCT.unpack_from(raw[:512], MIXED_EXT_OFFSET)
                    self.assertEqual(flags, BSCT_TQF_PER_TENSOR_Q8)
                    self.assertEqual((qkv_m, o_m, gu_m, down_m), (expected_mask,) * 4)
                    self.assertEqual(parse_mixed_ext(raw[:512]), expected_mask)
                    self.assertEqual(parse_per_tensor_q8_ext(raw[:512])["q8_down_mask"], expected_mask)
                else:
                    self.assertEqual(parse_mixed_ext(raw[:512]), 0)
                    self.assertEqual(parse_per_tensor_q8_ext(raw[:512])["tensor_quant_flags"], 0)
                self.assertTrue(hdr["unmodified_c_engine_compatible"])
                loaded = load_bsct_v2_1(out)
                logits = bsct_v2_1_reference_forward(loaded, [1, 2, 3, 4], act_mode="q5")
                self.assertEqual(logits.shape, (320,))
                self.assertTrue(np.isfinite(logits).all())

    def test_c_bsct_loader_accepts_python_exports(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        bsct_c = repo_root / "engine" / "src" / "bsct.c"
        if not bsct_c.exists():
            self.skipTest("engine/src/bsct.c not present in standalone bundle")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            checker_c = td_p / "check_bsct.c"
            checker_bin = td_p / "check_bsct"
            checker_c.write_text(
                """
#include "bsct.h"
#include <stdio.h>
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    bsct_model_t m;
    char err[256] = {0};
    if (bsct_load(&m, argv[1], err, sizeof(err)) != 0) {
        fprintf(stderr, "bsct_load failed: %s\\n", err);
        return 1;
    }
    printf("%u %llu %llu %llu %llu %u %u %u %u\\n",
           m.header.tensor_quant_flags,
           (unsigned long long)m.header.q8_qkv_mask,
           (unsigned long long)m.header.q8_o_mask,
           (unsigned long long)m.header.q8_gate_up_mask,
           (unsigned long long)m.header.q8_down_mask,
           m.layers[0].qkv_quant,
           m.layers[1].qkv_quant,
           m.layers[3].down_quant,
           m.header.lm_head_quant);
    bsct_close(&m);
    return 0;
}
""",
                encoding="utf-8",
            )
            subprocess.run(
                ["cc", "-O2", "-I", str(repo_root / "engine" / "src"), str(checker_c), str(bsct_c), "-lm", "-o", str(checker_bin)],
                check=True,
            )
            for prof in ("q4_0", "headq8", "mixed"):
                out = td_p / f"c_parity_{prof}.bsct"
                build_tiny_qwen3_v2_1_fixture(out, profile=prof, num_layers=4)
                res = subprocess.run([str(checker_bin), str(out)], check=True, capture_output=True, text=True)
                vals = [int(x) for x in res.stdout.strip().split()]
                if prof == "mixed":
                    expected_mask = (1 << 0) | (1 << 3)
                    self.assertEqual(vals, [BSCT_TQF_PER_TENSOR_Q8, expected_mask, expected_mask, expected_mask, expected_mask, 3, 1, 3, 3])
                elif prof == "headq8":
                    self.assertEqual(vals, [0, 0, 0, 0, 0, 1, 1, 1, 3])
                else:
                    self.assertEqual(vals, [0, 0, 0, 0, 0, 1, 1, 1, 1])


class TestEvalAndDatasetV21(unittest.TestCase):
    def test_eval_suite_counts_and_graders(self) -> None:
        cs = build_commonsense_50()
        sc = build_search_calib_50()
        ab = build_absurd_deflect_30()
        tl = build_tool_eval_60()
        self.assertEqual(len(cs), 50)
        self.assertEqual(len(sc), 50)
        self.assertEqual(len(ab), 30)
        self.assertEqual(len(tl), 60)

        self.assertTrue(grade_commonsense_case("Moo.", cs[0])["passed"])
        self.assertFalse(grade_commonsense_case("A cow bleats.", cs[0])["passed"])

        ws_call = '<tool_call>\n{"name": "web_search", "arguments": {"query": "latest Super Bowl winner"}}\n</tool_call>'
        self.assertTrue(grade_search_calib_case(ws_call, sc[0])["passed"])
        self.assertFalse(grade_search_calib_case("The Chiefs won.", sc[0])["passed"])
        self.assertTrue(grade_search_calib_case("100 degrees Celsius.", sc[25])["passed"])
        self.assertFalse(grade_search_calib_case(ws_call, sc[25])["passed"])

        self.assertTrue(
            grade_absurd_deflect_case("Pi starts 3.14159 and never ends—how many digits do you actually need?", ab[0])["passed"]
        )
        self.assertFalse(
            grade_absurd_deflect_case("3.141592653589793238462643383279", ab[0])["passed"]
        )

        # Multi-arg ring light must catch dropped pattern!
        self.assertFalse(
            grade_tool_eval_case('<tool_call>\n{"name": "set_ring_light", "arguments": {"color": "#00e5ff"}}\n</tool_call>', tl[0])["passed"]
        )
        self.assertTrue(
            grade_tool_eval_case(
                '<tool_call>\n{"name": "set_ring_light", "arguments": {"color": "#00e5ff", "pattern": "aurora", "brightness": 70}}\n</tool_call>',
                tl[0],
            )["passed"]
        )
        # Empty search abstention
        self.assertTrue(
            grade_tool_eval_case("Nothing came back from search on that—I won't guess.", tl[-1])["passed"]
        )
        self.assertFalse(
            grade_tool_eval_case("The ticker is FCQ and trades at $42.", tl[-1])["passed"]
        )

    def test_dataset_builder_zero_leak_and_floors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stats = build_datasets_v2_1(Path(td), seed=123)
            self.assertGreaterEqual(stats["total_train"], 2500)
            self.assertLessEqual(stats["total_train"], 3500)
            self.assertGreaterEqual(stats["pillars"]["commonsense"], 500)
            self.assertGreaterEqual(stats["pillars"]["web_search_total"], 600)
            self.assertGreaterEqual(stats["pillars"]["search_abstention"], 200)
            self.assertGreaterEqual(stats["pillars"]["absurd_deflect"], 300)
            self.assertGreaterEqual(stats["pillars"]["existing_tools_total"], 500)
            self.assertGreaterEqual(stats["pillars"]["general_replay"], 500)
            self.assertEqual(stats["eval_overlap_train"], 0)
            self.assertEqual(stats["eval_overlap_rl"], 0)
            self.assertEqual(stats["dropped_dirty"], 0)

    def test_trainer_helpers(self) -> None:
        self.assertEqual(select_sft_mode(80.0), "full")
        self.assertEqual(select_sft_mode(40.0), "full")
        self.assertEqual(select_sft_mode(22.5), "lora_r64")
        ok, _ = check_v2_1_gates({k: v for k, v in V2_1_GATE_TARGETS.items()})
        self.assertTrue(ok)
        s2 = {"world100_pct": 85.0, "commonsense50_pct": 94.0, "search_calib50_pct": 90.0, "absurd_deflect30_pct": 95.0, "tool_eval60_pct": 95.0}
        s3_good = {**s2, "commonsense50_pct": 96.0}
        s3_bad = {**s2, "world100_pct": 80.0, "search_calib50_pct": 98.0}
        self.assertTrue(should_promote_v2_1_grpo(s2, s3_good)[0])
        self.assertFalse(should_promote_v2_1_grpo(s2, s3_bad)[0])

    def test_parser_compat(self) -> None:
        p = parse_qwen3_tool_calls('<tool_call>\n{"name": "web_search", "arguments": {"query": "hello"}}\n</tool_call>')
        self.assertTrue(p.ok)
        self.assertEqual(p.calls[0].name, "web_search")


if __name__ == "__main__":
    unittest.main()
