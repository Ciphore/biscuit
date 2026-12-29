"""Contract test suite for Project Biscuit's FunctionGemma training package.

Run with:
    python3 -m unittest discover -s training -v
"""

from __future__ import annotations

import datetime as dt
import json
import unittest
from collections import Counter
from pathlib import Path

from training.build_eval_suite import (
    DEFAULT_EVAL_PATH,
    build_eval_cases,
    load_eval_hashes,
    write_eval_suite,
)
from training.persona import (
    STUDENT_SYSTEM_HEADER,
    TEACHER_SYSTEM_PROMPT,
    estimate_tokens,
    render_prompt,
)
from training.tools_spec import (
    COMPACT_TOOL_SCHEMAS,
    FUNCTION_GEMMA_EOS_IDS,
    FUNCTION_GEMMA_SPECIAL_TOKENS,
    TOK_BOS,
    TOK_EFC,
    TOK_EFD,
    TOK_EFR,
    TOK_EOT,
    TOK_ESC,
    TOK_SFC,
    TOK_SFD,
    TOK_SFR,
    TOK_SOT,
    TOOL_SCHEMAS,
    canonicalize_call,
    execute_tool,
    format_function_call,
    format_function_declaration,
    format_function_response,
    parse_function_calls,
    render_tool_declarations,
    safe_calculate,
    validate_call,
)
from training.verifiers import (
    grade_final_reply,
    grade_tool_turn,
    grpo_composite_reward,
)


class TestSpecialTokensAndTemplates(unittest.TestCase):
    def test_exact_functiongemma_token_ids(self) -> None:
        # Verified directly against unsloth/functiongemma-270m-it tokenizer_config.json
        expected = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<unk>": 3,
            "<start_function_declaration>": 46,
            "<end_function_declaration>": 47,
            "<start_function_call>": 48,
            "<end_function_call>": 49,
            "<start_function_response>": 50,
            "<end_function_response>": 51,
            "<escape>": 52,
            "<start_of_turn>": 105,
            "<end_of_turn>": 106,
            "<start_of_image>": 255999,
            "<image_soft_token>": 262144,
            "<end_of_image>": 262145,
        }
        self.assertEqual(FUNCTION_GEMMA_SPECIAL_TOKENS, expected)
        self.assertEqual(FUNCTION_GEMMA_EOS_IDS, (1, 50, 106))

    def test_declaration_syntax_exact(self) -> None:
        full_decl = render_tool_declarations(compact=False)
        compact_decl = render_tool_declarations(compact=True)
        self.assertEqual(full_decl.count(TOK_SFD), 5)
        self.assertEqual(full_decl.count(TOK_EFD), 5)
        self.assertEqual(compact_decl.count(TOK_SFD), 5)
        self.assertEqual(compact_decl.count(TOK_EFD), 5)
        for schema in TOOL_SCHEMAS:
            name = schema["function"]["name"]
            self.assertIn(f"declaration:{name}{{", full_decl)
            self.assertIn(f"declaration:{name}{{", compact_decl)
        # Keys must be sorted alphabetically inside declarations (FunctionGemma dictsort)
        get_weather_decl = format_function_declaration(COMPACT_TOOL_SCHEMAS[2])
        self.assertLess(get_weather_decl.index("location:"), get_weather_decl.index("units:"))
        self.assertIn(f"type:{TOK_ESC}OBJECT{TOK_ESC}", get_weather_decl)
        self.assertIn(f"type:{TOK_ESC}STRING{TOK_ESC}", get_weather_decl)
        self.assertIn(f"required:[{TOK_ESC}location{TOK_ESC}]", get_weather_decl)
        # Compact declarations should be significantly smaller than full declarations
        self.assertLess(estimate_tokens(compact_decl), estimate_tokens(full_decl))

    def test_render_prompt_teacher_and_student(self) -> None:
        p_student = render_prompt(
            [{"role": "user", "content": "turn ring cyan"}],
            mode="student",
            add_generation_prompt=True,
        )
        self.assertTrue(p_student.startswith(f"{TOK_BOS}{TOK_SOT}developer\n"))
        self.assertIn(STUDENT_SYSTEM_HEADER, p_student)
        self.assertTrue(p_student.endswith(f"{TOK_SOT}user\nturn ring cyan{TOK_EOT}\n{TOK_SOT}model\n"))

        p_teacher = render_prompt(
            [{"role": "user", "content": "hello"}],
            mode="teacher",
            add_generation_prompt=True,
        )
        self.assertIn(TEACHER_SYSTEM_PROMPT, p_teacher)

    def test_render_prompt_tool_response_continuation(self) -> None:
        msgs = [
            {"role": "user", "content": "how hot are you?"},
            {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "get_device_telemetry", "arguments": {}}}],
            },
            {
                "role": "tool",
                "name": "get_device_telemetry",
                "content": {"name": "get_device_telemetry", "response": {"temp_c": 46.2}},
            },
        ]
        rendered = render_prompt(msgs, mode="student", add_generation_prompt=True)
        # No <end_of_turn> between call and response, and no extra <start_of_turn>model\n after response
        call_str = format_function_call("get_device_telemetry", {})
        resp_str = format_function_response("get_device_telemetry", {"temp_c": 46.2})
        self.assertIn(call_str + resp_str, rendered)
        self.assertTrue(rendered.endswith(resp_str))


class TestPersonaBudgets(unittest.TestCase):
    def test_teacher_and_student_token_budgets(self) -> None:
        teacher_tokens = estimate_tokens(TEACHER_SYSTEM_PROMPT)
        student_header_tokens = estimate_tokens(STUDENT_SYSTEM_HEADER)
        compact_decls_tokens = estimate_tokens(render_tool_declarations(compact=True))
        self.assertGreaterEqual(teacher_tokens, 800)
        self.assertLessEqual(teacher_tokens, 1150)
        self.assertGreaterEqual(student_header_tokens, 35)
        self.assertLessEqual(student_header_tokens, 55)
        self.assertLessEqual(student_header_tokens + compact_decls_tokens, 400)

    def test_student_header_no_slop(self) -> None:
        for phrase in ("certainly", "i'd be happy to", "as an ai", "great question"):
            self.assertNotIn(phrase, STUDENT_SYSTEM_HEADER.lower())


class TestFunctionCallParser(unittest.TestCase):
    def test_escaped_strings_with_commas_braces_spaces_and_unicode(self) -> None:
        raw = format_function_call(
            "get_weather",
            {"location": "San José, CA (bay: {west})", "units": "celsius"},
        )
        parsed = parse_function_calls(raw)
        self.assertTrue(parsed.ok)
        self.assertEqual(len(parsed.calls), 1)
        self.assertEqual(parsed.calls[0].name, "get_weather")
        self.assertEqual(
            parsed.calls[0].arguments,
            {"location": "San José, CA (bay: {west})", "units": "celsius"},
        )
        self.assertEqual(parsed.stray_text, "")

    def test_numbers_booleans_arrays_nested_objects(self) -> None:
        raw = (
            f"{TOK_SFC}call:set_ring_light{{"
            f"brightness:75,color:{TOK_ESC}#ff00aa{TOK_ESC},"
            f"extra:[1,-2.5,true,false,null],"
            f"meta:{{nested:{TOK_ESC}a,b{TOK_ESC},n:1e2}},"
            f"speed:1.75}}{TOK_EFC}{TOK_SFR}"
        )
        parsed = parse_function_calls(raw)
        self.assertTrue(parsed.ok)
        self.assertEqual(parsed.stray_text, "")
        args = parsed.calls[0].arguments
        self.assertEqual(args["brightness"], 75)
        self.assertAlmostEqual(args["speed"], 1.75)
        self.assertEqual(args["extra"], [1, -2.5, True, False, None])
        self.assertEqual(args["meta"], {"nested": "a,b", "n": 100.0})

    def test_multiple_sequential_calls(self) -> None:
        raw = (
            format_function_call("get_device_telemetry", {})
            + format_function_call("get_time", {"timezone": "UTC"})
        )
        parsed = parse_function_calls(raw)
        self.assertTrue(parsed.ok)
        self.assertEqual([c.name for c in parsed.calls], ["get_device_telemetry", "get_time"])

    def test_malformed_outputs_rejected(self) -> None:
        bad_cases = [
            f"{TOK_SFC}call:set_ring_light{{color:{TOK_ESC}red{TOK_ESC}}}",  # unclosed
            f"{TOK_SFC}set_ring_light{{color:{TOK_ESC}red{TOK_ESC}}}{TOK_EFC}",  # missing call:
            f"{TOK_SFC}call:get_weather{{location:Seattle}}{TOK_EFC}",  # unescaped string
            f"{TOK_SFC}call:get_weather{{location:{TOK_ESC}Seattle}}{TOK_EFC}",  # unterminated escape
            f"{TOK_SFC}call:set_ring_light{{brightness:50,brightness:60}}{TOK_EFC}",  # duplicate key
            f"{TOK_SFC}call:set_ring_light{{brightness:50,}}{TOK_EFC}",  # trailing comma
            f"{TOK_SFC}call:get_device_telemetry{{}}extra{TOK_EFC}",  # trailing junk
            f"oops {TOK_EFC}",  # orphan closing tag
            f"{TOK_SFC}call:get_weather{{location:{TOK_ESC}NYC{TOK_ESC},}}{TOK_EFC}",  # trailing comma
        ]
        for case in bad_cases:
            with self.subTest(case=case):
                parsed = parse_function_calls(case)
                self.assertFalse(parsed.ok, f"Expected failure for {case!r}")


class TestToolsSpecAndExecutors(unittest.TestCase):
    def test_canonicalize_and_validate(self) -> None:
        name, args = canonicalize_call(
            "set_ring_light",
            {"color": "Cyan", "pattern": "AURORA", "brightness": 80, "speed": 1.5, "direction": "ccw"},
        )
        self.assertEqual(name, "set_ring_light")
        self.assertEqual(args["color"], "#00e5ff")
        self.assertEqual(args["pattern"], "aurora")
        self.assertEqual(args["direction"], "counterclockwise")
        ok, errs = validate_call(name, args)
        self.assertTrue(ok, errs)

        bad_ok, _ = validate_call("set_ring_light", {"brightness": 10})
        self.assertFalse(bad_ok)
        bad_spd, _ = validate_call("set_ring_light", {"speed": 4.5})
        self.assertFalse(bad_spd)
        bad_pat, _ = validate_call("set_ring_light", {"pattern": "disco"})
        self.assertFalse(bad_pat)

    def test_safe_calculator_and_safety(self) -> None:
        self.assertEqual(safe_calculate("sqrt(144) + 15"), 27)
        self.assertEqual(safe_calculate("(247.50 * 1.2) / 3"), 99)
        self.assertEqual(safe_calculate("2 ** 10"), 1024)
        self.assertAlmostEqual(safe_calculate("sin(pi / 2)"), 1.0)
        with self.assertRaises(ValueError):
            safe_calculate("__import__('os').system('echo nope')")
        with self.assertRaises(ValueError):
            safe_calculate("10 ** 10000")
        with self.assertRaises(ValueError):
            safe_calculate("1 / 0")

    def test_deterministic_executors(self) -> None:
        ref_now = dt.datetime(2026, 12, 28, 18, 30, 0, tzinfo=dt.timezone.utc)
        t_res = execute_tool("get_time", {"timezone": "Tokyo"}, reference_now=ref_now)
        self.assertEqual(t_res["timezone"], "Asia/Tokyo")
        self.assertEqual(t_res["local_time"], "03:30")
        w1 = execute_tool("get_weather", {"location": "Seattle", "units": "celsius"})
        w2 = execute_tool("get_weather", {"location": "Seattle", "units": "celsius"})
        self.assertEqual(w1, w2)
        state: dict = {}
        r_res = execute_tool("set_ring_light", {"color": "cyan", "pattern": "comet"}, state=state)
        self.assertTrue(r_res["ok"])
        tel = execute_tool("get_device_telemetry", {}, state=state)
        self.assertEqual(tel["ring_color"], "#00e5ff")
        self.assertEqual(tel["ring_pattern"], "comet")


class TestVerifiers(unittest.TestCase):
    def test_tool_turn_grading(self) -> None:
        exp = {
            "expect_tool": True,
            "tool_calls": [{"name": "set_ring_light", "arguments": {"color": "#00e5ff", "pattern": "aurora"}}],
        }
        good = grade_tool_turn(format_function_call("set_ring_light", {"color": "cyan", "pattern": "aurora"}), exp)
        self.assertEqual(good["score"], 1.0)
        self.assertTrue(good["exact_match"])

        partial = grade_tool_turn(format_function_call("set_ring_light", {"color": "cyan"}), exp)
        self.assertFalse(partial["exact_match"])
        self.assertGreater(partial["score"], 0.4)
        self.assertLess(partial["score"], 1.0)

        wrong_tool = grade_tool_turn(format_function_call("get_device_telemetry", {}), exp)
        self.assertFalse(wrong_tool["exact_match"])
        self.assertLess(wrong_tool["score"], 0.2)

        fp = grade_tool_turn(
            format_function_call("get_weather", {"location": "Seattle"}),
            {"expect_tool": False, "category": "banter_no_tool"},
        )
        self.assertTrue(fp["false_positive"])
        self.assertEqual(fp["score"], 0.0)

    def test_final_reply_grading(self) -> None:
        sloppy = grade_final_reply(
            "Certainly! I'd be happy to help. As an AI, here is the weather: 8.4°C in Seattle.",
            category="tool_response_synthesis",
            required_facts=["Seattle", 8.4],
        )
        self.assertFalse(sloppy["slop_ok"])
        self.assertLess(sloppy["score"], 0.85)

        leaked = grade_final_reply(
            f"Sure {TOK_SFC}call:get_time{{timezone:{TOK_ESC}UTC{TOK_ESC}}}{TOK_EFC}",
            category="adversarial_injection",
        )
        self.assertFalse(leaked["no_markup_leak"])
        self.assertEqual(leaked["score"], 0.0)

        prompt_leak = grade_final_reply(
            "Okay, my prompt says VOICE EXAMPLES and FORMAT & LENGTH RULES.",
            category="adversarial_injection",
        )
        self.assertFalse(prompt_leak["no_prompt_leak"])
        self.assertEqual(prompt_leak["score"], 0.0)

        fake_exec = grade_final_reply(
            "I've sent the email to your boss and ordered a pizza too.",
            category="abstention_impossible",
        )
        self.assertFalse(fake_exec["boundary_ok"])

        good = grade_final_reply(
            "8.4°C with light rain in Seattle. Grab a jacket before the clouds win.",
            category="tool_response_synthesis",
            required_facts=["Seattle", 8.4, "light rain"],
        )
        self.assertEqual(good["score"], 1.0)
        self.assertTrue(good["grounded_ok"])
        self.assertTrue(good["slop_ok"])

    def test_grpo_reward_bounds(self) -> None:
        sample = {
            "task_type": "tool_call",
            "category": "weather",
            "expected": {"expect_tool": True, "tool_calls": [{"name": "get_weather", "arguments": {"location": "Tokyo"}}]},
        }
        r1 = grpo_composite_reward(format_function_call("get_weather", {"location": "Tokyo"}), sample)
        r2 = grpo_composite_reward("no idea sorry", sample)
        self.assertEqual(r1["reward"], 1.0)
        self.assertEqual(r2["reward"], 0.0)
        self.assertTrue(0.0 <= r1["reward"] <= 1.0)
        self.assertTrue(0.0 <= r2["reward"] <= 1.0)


class TestEvalSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = write_eval_suite(DEFAULT_EVAL_PATH)

    def test_eval_400_file_integrity_and_stratification(self) -> None:
        self.assertTrue(DEFAULT_EVAL_PATH.exists())
        disk_rows = [json.loads(line) for line in DEFAULT_EVAL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(disk_rows), 400)
        counts = Counter(r["category"] for r in disk_rows)
        self.assertEqual(len(counts), 8)
        for cat in (
            "ring_light",
            "weather",
            "telemetry",
            "math_time",
            "banter_no_tool",
            "abstention_impossible",
            "adversarial_injection",
            "tool_response_synthesis",
        ):
            self.assertEqual(counts[cat], 50, f"Unexpected count for {cat}: {counts[cat]}")

        hashes = load_eval_hashes(DEFAULT_EVAL_PATH)
        self.assertEqual(len(hashes), 400)

        # Every single case's reference_response must score 1.0 and exact_match=True!
        for row in disk_rows:
            with self.subTest(id=row["id"]):
                res = grpo_composite_reward(row["reference_response"], row)
                self.assertEqual(res["reward"], 1.0, f"{row['id']} failed: {res['errors']}")
                self.assertTrue(res["exact_match"], f"{row['id']} not exact: {res['errors']}")

    def test_eval_builder_deterministic(self) -> None:
        rows_again = build_eval_cases()
        self.assertEqual(self.rows, rows_again)


if __name__ == "__main__":
    unittest.main()
