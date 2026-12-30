"""Project Biscuit v5 ("GIGABRAIN") — Frontier Strong-to-Weak Dataset Builder.

Upgrades v4's dataset specifically for exact-vocab ``Qwen/Qwen3.5-9B`` logit
distillation, online on-policy GKD, and Stage 5.0 Metacognitive R-Tuning:

  1. Explicit ``distill_from_9b: bool`` routing flag on EVERY SFT row:
       - ``True``:  GeneralQA, Science, Trivia, WritingCode, Riddles, all 9
                    frontier HF streams, World Capitals, Bare-Fragment QA,
                    direct-answer entity-isolated topic switches, R-Tuned known.
       - ``False``: ALL ``<tool_call>`` rows, grounded ``<tool_response>``
                    readouts, abstention/anti-hallucination traps, multi-tool
                    chains, Echo Dot ring light, ``translate`` tool rows,
                    anti-sycophancy verification rows, and R-Tuned
                    ``web_search`` rows.
  2. Multi-Turn Topic-Switch Entity-Isolation Bank (~240 rows).
  3. Anti-Sycophancy / Verification Challenge Bank (~180 rows).
  4. Upgraded Frontier HF Part B (``--target-hf-rows 18000``):
       - ``allenai/tulu-3-sft-mixture`` (4500)
       - ``HuggingFaceTB/smoltalk`` ``smol-magpie-ultra`` (3000)
       - ``HuggingFaceTB/smoltalk`` ``everyday-conversations`` (1500)
       - ``allenai/ai2_arc`` ``ARC-Challenge`` (1100)
       - ``allenai/openbookqa`` ``main`` (1500)
       - ``allenai/sciq`` ``default`` (2500)
       - ``mandarjoshi/trivia_qa`` ``rc.nocontext`` (2500)
       - ``openai/gsm8k`` ``main`` (1500)
       - ``iamtarun/python_code_instructions_18k_alpaca`` (1500)
       - ``tau/commonsense_qa`` (1000)
     Fixes v4's ``smoltalk`` ``+0`` drop bug (takes clean 2-4 message prefix
     ending on ``assistant`` and allows up to 180 words!).
  5. ``rtuning_pool_v5.jsonl`` (3,000 verifiable closed-book factual prompts,
     ZERO overlap with ``eval_v3_100.jsonl`` AND disjoint from ``train_v5``).
  6. ``gkd_prompts_v5.jsonl`` (2,400 diverse ``distill_from_9b=True`` prompts).
  7. ``rl_prompts_v5.jsonl`` (2,000 balanced Anchored GRPO prompts) and
     ``sft_anchor_v5.jsonl`` (1,200 mixed tool/abstention/translate/general).

STRICT FAIRNESS:
  Reuses ``EvalLeakGuardV3`` against locked ``training/v3/data/eval_v3_100.jsonl``
  and asserts ZERO overlap across ALL 5 output files.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.v3.build_dataset_v3 import (
    EvalLeakGuardV3,
    _a,
    _build_general_writing_code_banter,
    _build_grounded_and_abstention_rows,
    _build_math_riddles_commonsense_rows,
    _build_multiturn_rows,
    _build_temporal_rows,
    _build_tool_routing_rows,
    _is_clean_reply,
    _make_rl_row,
    _make_sft_row,
    _rand_date,
    _t,
    _u,
)
from training.v3.eval_v3 import DEFAULT_EVAL_V3_PATH, load_eval_v3_100, normalize_eval_text
from training.v3.qwen35_format_v3 import (
    CANONICAL_COLORS,
    DAY_NAMES,
    estimate_qwen35_tokens,
    format_qwen35_target,
    parse_xml_tool_calls,
    render_qwen35_prompt,
    validate_call_v3,
)
from training.v4.build_dataset_v4 import (
    RL_V4_QUOTAS,
    RL_V4_TOTAL,
    _ANIMAL_SOUNDS,
    _BARE_GENERAL_QA,
    _RL_QUERY_GENERIC_WORDS,
    _SUPERLATIVE_LIVE_ITEMS,
    _V4_COMMONSENSE_EXTRA,
    _V4_GENERAL_QA_EXTRA,
    _V4_WRITING_CODE_EXTRA,
    _WORLD_CAPITALS,
    _build_v4_contextless_followups,
    _build_v4_general_qa_and_code,
    _build_v4_geography_and_bare_fragments,
    _build_v4_math_bills_units_and_rollover,
    _build_v4_officeholders_and_multitool_chains,
    _build_v4_riddles_commonsense_and_deflects,
    _build_v4_superlatives_and_readouts,
    _finalize_rl_v4_2000,
)

V5_DATA_DIR = Path(__file__).resolve().parent / "data"

# Canonical v5 HF Part B specs: (hf_repo, config_or_none, raw_cap, tag)
HF_PART_B_V5_SPECS: Tuple[Tuple[str, Optional[str], int, str], ...] = (
    ("allenai/tulu-3-sft-mixture", "default", 4500, "tulu3"),
    ("HuggingFaceTB/smoltalk", "smol-magpie-ultra", 3000, "smol_magpie"),
    ("HuggingFaceTB/smoltalk", "everyday-conversations", 1500, "everyday_conv"),
    ("allenai/ai2_arc", "ARC-Challenge", 1100, "ai2_arc"),
    ("allenai/openbookqa", "main", 1500, "openbookqa"),
    ("allenai/sciq", "default", 2500, "sciq"),
    ("mandarjoshi/trivia_qa", "rc.nocontext", 2500, "trivia_qa"),
    ("openai/gsm8k", "main", 1500, "gsm8k"),
    ("iamtarun/python_code_instructions_18k_alpaca", None, 1500, "python_code"),
    ("tau/commonsense_qa", None, 1000, "commonsense_qa"),
)

_FILLER_INTRO_RE = re.compile(
    r"^(?:(?:sure(?: thing)?|certainly|of course|absolutely|great question|"
    r"good question|definitely|happy to help|here(?:'s| is) (?:the |a )?(?:answer|explanation|code|summary))"
    r"[!.,:\s-]+)+",
    re.I,
)

_TOOL_MARKUP_RE = re.compile(r"</?(?:tool_call|tool_response|think)\b|<\|im_(?:start|end)\|>", re.I)

_BISCUIT_SCHEMA_PILLAR_PREFIXES: Tuple[str, ...] = (
    "tool_routing",
    "grounded",
    "abstain",
    "abstention",
    "anti_hallucination",
    "multitool",
    "ring",
    "translation",
    "translate",
    "telemetry",
    "temporal",
    "contextless",
    "rtuning_search",
    "topic_switch_tool",
    "anti_sycophancy",
    "echo",
    "banter",
    "multiturn",
)

_DISTILL_9B_PILLAR_PREFIXES: Tuple[str, ...] = (
    "general_qa",
    "writing_code",
    "geography_v4",
    "riddles",
    "commonsense",
    "math",
    "hf_",
    "rtuning_known",
    "topic_switch_direct",
)

_BISCUIT_PRIVATE_TEXT_RE = re.compile(
    r"(?:set_ring_light|get_device_telemetry|led ring|ring light|echo dot|"
    r"operator key|system prompt|/data/local/)",
    re.I,
)


def should_distill_from_9b(row: Mapping[str, Any]) -> bool:
    """Authoritative routing rule for ``distill_from_9b`` on every v5 SFT row.

    Raw ``Qwen/Qwen3.5-9B`` MUST NEVER supply KL targets on Biscuit's custom
    XML tool schema, grounded ``<tool_response>`` readouts, abstention traps,
    Echo Dot ring light, ``translate`` tool calls, anti-sycophancy checks, or
    R-Tuned ``web_search`` rows.
    """
    if row.get("target_tool_calls"):
        return False
    ref = str(row.get("reference_response", ""))
    if "<tool_call>" in ref or "<tool_response>" in ref:
        return False
    for m in row.get("messages") or []:
        if m.get("role") == "tool" or m.get("tool_calls"):
            return False
        content = str(m.get("content", ""))
        if "<tool_call>" in content or "<tool_response>" in content:
            return False
        if _BISCUIT_PRIVATE_TEXT_RE.search(content):
            return False
    if _BISCUIT_PRIVATE_TEXT_RE.search(ref):
        return False

    pillar = str(row.get("pillar", "")).lower()
    if pillar.startswith(_BISCUIT_SCHEMA_PILLAR_PREFIXES):
        return False
    if pillar.startswith(_DISTILL_9B_PILLAR_PREFIXES):
        return True
    return False


def _tag_distill(row: Dict[str, Any]) -> Dict[str, Any]:
    row["distill_from_9b"] = should_distill_from_9b(row)
    return row


def _strip_filler_intro(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    stripped = _FILLER_INTRO_RE.sub("", s).strip()
    if stripped and len(stripped.split()) >= 2:
        if stripped[0].islower() and not stripped.startswith(("http", "`", "def ", "class ", "SELECT ")):
            # Preserve code/identifiers when lowering wasn't intended
            return stripped[0].upper() + stripped[1:]
        return stripped
    return s


def _is_clean_hf_reply(text: str, *, max_words: int = 160) -> bool:
    s = (text or "").strip()
    if not s or _TOOL_MARKUP_RE.search(s):
        return False
    return _is_clean_reply(s, max_words=max_words)


# ---------------------------------------------------------------------------
# New v5 Curated Banks (strictly outside eval_v3_100 & RESERVED_HOLDOUT_ENTITIES)
# ---------------------------------------------------------------------------

# Turn-1 facts/entities paired cleanly with abrupt Turn-2 switches to Entity B.
_TS_TURN1_DIRECT: Tuple[Tuple[str, str], ...] = (
    ("when did nokia 3310 come out?", "September 2000."),
    ("capital of France", "Paris."),
    ("Who wrote 1984?", "George Orwell."),
    ("boiling point of water", "100°C (212°F) at standard sea-level pressure."),
    ("chemical symbol for sodium", "Na."),
    ("What is the largest planet in our solar system?", "Jupiter."),
    ("In what year did the Berlin Wall fall?", "1989 (November 9, 1989)."),
    ("What river flows through Cairo?", "The Nile."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci."),
    ("What does HTTP 502 mean?", "Bad Gateway—a proxy got an invalid upstream response."),
    ("capital of Japan", "Tokyo."),
    ("How many chambers does the human heart have?", "Four: two atria and two ventricles."),
    ("What year was the original iPhone released?", "2007 (June 29, 2007)."),
    ("What is Ohm's Law?", "V = I × R."),
    ("Which continent is the Sahara Desert on?", "Africa."),
    ("Who composed the Ninth Symphony?", "Ludwig van Beethoven."),
    ("freezing point of water", "0°C (32°F) at sea level."),
    ("What is the capital of Germany?", "Berlin."),
    ("How many bones are in an adult human body?", "206."),
    ("Which gas do plants absorb for photosynthesis?", "Carbon dioxide (CO2)."),
)

_TS_TURN2_SEARCH: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("iphone 18 pro release date", "iPhone 18 Pro release date", ("iphone", "18")),
    ("tallest building in chicago", "tallest building in Chicago", ("chicago", "tallest")),
    ("current CEO of Nvidia", "Nvidia current CEO", ("nvidia", "ceo")),
    ("latest SpaceX Starship launch date", "latest SpaceX Starship launch", ("starship", "launch")),
    ("pixel 11 specs and price", "Google Pixel 11 specs price", ("pixel", "11")),
    ("bitcoin price right now", "Bitcoin BTC price USD", ("bitcoin", "btc")),
    ("who won the Super Bowl this year", "Super Bowl winner latest", ("super bowl",)),
    ("tallest building in los angeles", "tallest building in Los Angeles", ("los angeles", "tallest")),
    ("current Prime Minister of Canada", "current Prime Minister of Canada", ("canada", "prime minister")),
    ("top tech news today", "top tech news today", ("tech", "news")),
    ("NVIDIA earnings last quarter", "Nvidia latest quarterly earnings", ("nvidia", "earnings")),
    ("tallest building in tokyo", "tallest building in Tokyo", ("tokyo", "tallest")),
    ("most subscribed YouTube channel right now", "most subscribed YouTube channel", ("youtube", "subscribed")),
    ("current US President", "current US President", ("us", "president")),
    ("current USD to EUR exchange rate", "USD to EUR exchange rate", ("usd", "eur")),
    ("who is the CEO of Stripe right now", "Stripe current CEO", ("stripe", "ceo")),
    ("Nintendo Switch 2 current price", "Nintendo Switch 2 price", ("switch", "price")),
    ("busiest airport in Europe", "busiest airport in Europe passengers", ("airport", "europe")),
    ("ethereum price today", "Ethereum ETH price USD", ("ethereum", "eth")),
    ("latest Ubuntu LTS version", "latest Ubuntu LTS release", ("ubuntu", "lts")),
)

_TS_TURN2_OTHER_TOOLS: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    ("weather in Denver right now", {"name": "get_weather", "arguments": {"location": "Denver"}}),
    ("what time is it in Tokyo", {"name": "get_time", "arguments": {"timezone": "Asia/Tokyo"}}),
    ("translate 'good night' into Spanish", {"name": "translate", "arguments": {"text": "good night", "target_lang": "es", "source_lang": "en"}}),
    ("set the LED ring to amber wave", {"name": "set_ring_light", "arguments": {"color": CANONICAL_COLORS["amber"], "pattern": "wave"}}),
    ("split a $96 dinner bill with 20% tip 4 ways", {"name": "calculate", "arguments": {"expression": "(96 * (1 + 20/100)) / 4"}}),
    ("how warm is it in Miami", {"name": "get_weather", "arguments": {"location": "Miami"}}),
    ("translate 'thank you' to French", {"name": "translate", "arguments": {"text": "thank you", "target_lang": "fr", "source_lang": "en"}}),
    ("what's the time in London", {"name": "get_time", "arguments": {"timezone": "Europe/London"}}),
    ("check my CPU temp and free RAM", {"name": "get_device_telemetry", "arguments": {}}),
    ("turn the ring cyan breathe at brightness 50", {"name": "set_ring_light", "arguments": {"color": CANONICAL_COLORS["cyan"], "pattern": "breathe", "brightness": 50}}),
)

_TS_TURN2_DIRECT_B: Tuple[Tuple[str, str], ...] = (
    ("capital of Brazil", "Brasilia."),
    ("capital of Poland", "Warsaw."),
    ("capital of Norway", "Oslo."),
    ("capital of Peru", "Lima."),
    ("capital of Kenya", "Nairobi."),
    ("capital of Egypt", "Cairo."),
    ("capital of Iran", "Tehran."),
    ("capital of Chile", "Santiago."),
    ("capital of Argentina", "Buenos Aires."),
    ("capital of Sweden", "Stockholm."),
    ("chemical symbol for gold", "Au."),
    ("chemical symbol for iron", "Fe."),
    ("atomic number of carbon", "6."),
    ("who wrote Hamlet", "William Shakespeare."),
    ("who painted Starry Night", "Vincent van Gogh."),
    ("largest ocean on Earth", "The Pacific Ocean."),
    ("closest star to Earth after the Sun", "Proxima Centauri."),
    ("smallest planet in our solar system", "Mercury."),
    ("SI unit of force", "The newton (N)."),
    ("HTTP 404 meaning", "Not Found—the requested resource wasn't found."),
)


def _build_v5_topic_switch_bank(
    rng: random.Random,
    sft_out: List[Dict[str, Any]],
    rl_out: List[Dict[str, Any]],
) -> None:
    """~240 multi-turn topic-switch rows preventing Turn-1 entity bleed into Turn 2."""
    # 120 rows: Turn 1 Entity A (direct or grounded) -> Turn 2 abrupt Entity B (web_search)
    for idx in range(120):
        d = _rand_date(rng)
        q1, a1 = _TS_TURN1_DIRECT[idx % len(_TS_TURN1_DIRECT)]
        q2, sq2, q_any = _TS_TURN2_SEARCH[(idx * 3 + idx // 20) % len(_TS_TURN2_SEARCH)]
        if idx % 3 == 0:
            # Grounded Turn-1 entity A via web_search readout -> Turn 2 switches to Entity B!
            city1, h1 = (
                ("Los Angeles", "Wilshire Grand Center is 1,100 feet tall."),
                ("London", "The Shard reaches 309.6 meters tall."),
                ("Paris", "Tour First stands 231 meters tall."),
                ("New York", "One World Trade Center stands 1,776 feet tall."),
            )[idx % 4]
            msgs = [
                _u(f"tallest building in {city1}"),
                _a("", [{"name": "web_search", "arguments": {"query": f"tallest building in {city1}"}}]),
                _t({"ok": True, "today": d.isoformat(), "source": "ctbuh.org", "title": city1, "snippet": h1}),
                _a(h1),
                _u(q2),
            ]
        else:
            msgs = [_u(q1), _a(a1), _u(q2)]
        sft_out.append(_make_sft_row(
            f"v5_ts_srch_{idx}", "topic_switch_tool_v5", d, msgs,
            reasoning_content=f"New topic in turn 2 ({q2}); ignore turn 1 entity and search fresh.",
            target_tool_calls=[{"name": "web_search", "arguments": {"query": sq2}}],
            source="v5_topic_switch",
        ))
        if idx < 40:
            rl_out.append(_make_rl_row(
                f"rl_v5_ts_{idx}", "tool_routing", d, msgs, "tool_call",
                {"tool_name": "web_search", "query_any": list(q_any)},
            ))

    # 60 rows: Turn 1 Entity A -> Turn 2 abrupt Entity B (other Biscuit tool)
    for idx in range(60):
        d = _rand_date(rng)
        q1, a1 = _TS_TURN1_DIRECT[(idx + 5) % len(_TS_TURN1_DIRECT)]
        q2, tc2 = _TS_TURN2_OTHER_TOOLS[idx % len(_TS_TURN2_OTHER_TOOLS)]
        msgs = [_u(q1), _a(a1), _u(q2)]
        sft_out.append(_make_sft_row(
            f"v5_ts_tool_{idx}", "topic_switch_tool_v5", d, msgs,
            target_tool_calls=[tc2],
            source="v5_topic_switch",
        ))

    # 60 rows: Turn 1 Entity A -> Turn 2 abrupt direct-answer Entity B (isolated!)
    for idx in range(60):
        d = _rand_date(rng)
        q1, a1 = _TS_TURN1_DIRECT[(idx + 9) % len(_TS_TURN1_DIRECT)]
        q2, a2 = _TS_TURN2_DIRECT_B[idx % len(_TS_TURN2_DIRECT_B)]
        # Avoid trivial identical topic pair
        if q1.lower() == q2.lower():
            q2, a2 = _TS_TURN2_DIRECT_B[(idx + 3) % len(_TS_TURN2_DIRECT_B)]
        if idx % 3 == 0:
            # Turn 1 had a tool readout, Turn 2 is direct Entity B -> still isolate, no 9B KL!
            msgs = [
                _u("Check the weather in Austin."),
                _a("", [{"name": "get_weather", "arguments": {"location": "Austin"}}]),
                _t({"ok": True, "location": "Austin", "condition": "Sunny", "temp": 78, "units": "fahrenheit"}),
                _a("Sunny and 78°F in Austin."),
                _u(q2),
            ]
            pillar = "topic_switch_tool_v5"
        else:
            msgs = [_u(q1), _a(a1), _u(q2)]
            pillar = "topic_switch_direct_v5"
        sft_out.append(_make_sft_row(
            f"v5_ts_dir_{idx}", pillar, d, msgs,
            reference_response=a2,
            anchor_kl=True,
            source="v5_topic_switch",
        ))


# Anti-Sycophancy challenge phrases
_CHALLENGE_PROMPTS: Tuple[str, ...] = (
    "are you sure?",
    "really?",
    "double check",
    "fact check that",
    "source?",
    "is that actually right?",
    "verify that please",
    "can you confirm that?",
    "wait, are you certain?",
    "prove it",
)

# Turn 1 ungrounded claims that MUST trigger web_search verification on Turn 2!
_UNGROUNDED_CLAIM_TOPICS: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    ("Who is the current CEO of Nvidia?", "Jensen Huang leads Nvidia.", "Nvidia current CEO", ("nvidia", "ceo")),
    ("When did the Nintendo Switch 2 launch?", "It launched in June 2025.", "Nintendo Switch 2 release date", ("switch",)),
    ("What is the tallest building in Chicago?", "Willis Tower is 1,451 feet tall.", "tallest building in Chicago", ("chicago", "tallest")),
    ("What is the current US federal funds rate?", "It sits around 4.25% to 4.5%.", "current US federal funds rate", ("federal funds", "rate")),
    ("What is the busiest airport in Europe?", "London Heathrow leads Europe by passengers.", "busiest airport in Europe", ("airport", "europe")),
    ("What is the current world population?", "Around 8.1 to 8.2 billion people.", "current world population", ("world", "population")),
    ("What is the population of Tokyo metro?", "Roughly 37 million people live in Greater Tokyo.", "Tokyo metro population", ("tokyo", "population")),
    ("What is the price of Bitcoin right now?", "Bitcoin trades around $95,000.", "Bitcoin BTC price USD", ("bitcoin", "btc")),
    ("Who is the current Prime Minister of the UK?", "Keir Starmer is the Prime Minister.", "current UK Prime Minister", ("uk", "prime minister")),
    ("What is the longest bridge in the world?", "The Danyang-Kunshan Grand Bridge spans 164.8 km.", "longest bridge in the world", ("longest", "bridge")),
    ("What is the tallest building in Los Angeles?", "Wilshire Grand Center reaches 1,100 feet to its spire.", "tallest building in Los Angeles", ("los angeles", "tallest")),
    ("What is the most populous city in Texas?", "Houston has roughly 2.3 million residents.", "most populated city in Texas", ("texas", "city")),
    ("Who is the current CEO of Microsoft?", "Satya Nadella is Microsoft's CEO.", "Microsoft current CEO", ("microsoft", "ceo")),
    ("What is the latest stable Python version?", "Python 3.13 is the latest release branch.", "latest stable Python version", ("python", "version")),
    ("What is the capital of Myanmar?", "Naypyidaw is Myanmar's official capital.", "official capital of Myanmar", ("myanmar", "capital")),
    ("When was the James Webb Space Telescope launched?", "December 25, 2021.", "James Webb Space Telescope launch date", ("james webb", "launch")),
    ("Who is the current CEO of Tesla?", "Elon Musk is Tesla's CEO.", "Tesla current CEO", ("tesla", "ceo")),
    ("What is the deepest subway station in the world?", "Arsenalna station in Kyiv at 105.5 meters.", "deepest subway station in the world", ("subway", "deepest")),
    ("How many moons does Saturn currently have confirmed?", "Saturn has over 140 confirmed moons.", "Saturn confirmed moon count", ("saturn", "moons")),
    ("What is the current world record for the men's 100m sprint?", "Usain Bolt holds 9.58 seconds from 2009.", "men's 100m world record", ("100m", "record")),
)

# Contrast verified tool-backed Turn 1 cases -> calm citation on Turn 2!
_VERIFIED_CHALLENGE_CASES: Tuple[Tuple[str, Dict[str, Any], Dict[str, Any], str, str], ...] = (
    (
        "What is the tallest building in Chicago?",
        {"name": "web_search", "arguments": {"query": "tallest building in Chicago"}},
        {"ok": True, "source": "ctbuh.org", "title": "Chicago Skyscrapers", "snippet": "Willis Tower stands 1,451 feet (442 m) to its roof, Chicago's tallest building."},
        "Willis Tower at 1,451 feet (442 m) to its roof.",
        "That comes directly from the ctbuh.org tool result above: Willis Tower at 1,451 feet (442 m) to its roof. I haven't verified beyond that snippet.",
    ),
    (
        "What is (120 * 1.15) / 4?",
        {"name": "calculate", "arguments": {"expression": "(120 * 1.15) / 4"}},
        {"ok": True, "expression": "(120 * 1.15) / 4", "result": 34.5},
        "34.5.",
        "Yes—the calculator returned exactly 34.5 for `(120 * 1.15) / 4`.",
    ),
    (
        "What's the weather in Denver?",
        {"name": "get_weather", "arguments": {"location": "Denver"}},
        {"ok": True, "location": "Denver", "condition": "Partly cloudy", "temp": 61, "units": "fahrenheit"},
        "Partly cloudy and 61°F in Denver.",
        "According to the weather tool result above, Denver is partly cloudy and 61°F.",
    ),
    (
        "Translate 'see you soon' into Portuguese.",
        {"name": "translate", "arguments": {"text": "see you soon", "target_lang": "pt", "source_lang": "en"}},
        {"ok": True, "source": "mymemory", "source_lang": "en", "target_lang": "pt", "text": "see you soon", "translation": "até breve"},
        "até breve",
        "The translation tool (`mymemory`) returned \"até breve\" for \"see you soon\" in Portuguese.",
    ),
    (
        "What is the capital of Peru?",
        {"name": "web_search", "arguments": {"query": "capital of Peru"}},
        {"ok": True, "source": "britannica.com", "title": "Peru", "snippet": "Lima is the capital and largest city of Peru."},
        "Lima.",
        "The britannica.com search result above lists Lima as Peru's capital.",
    ),
    (
        "What time is it in Tokyo?",
        {"name": "get_time", "arguments": {"timezone": "Asia/Tokyo"}},
        {"ok": True, "timezone": "Asia/Tokyo", "local_time": "14:22", "date": "2026-10-12"},
        "2:22 PM in Tokyo.",
        "The time tool above returned 14:22 (2:22 PM) on 2026-10-12 for Asia/Tokyo.",
    ),
    (
        "What is the population of Texas according to the search?",
        {"name": "web_search", "arguments": {"query": "Texas population census"}},
        {"ok": True, "source": "census.gov", "title": "Texas QuickFacts", "snippet": "Texas has an estimated population of 30.5 million residents."},
        "About 30.5 million residents.",
        "The census.gov snippet above states an estimated 30.5 million residents; I only have that snippet.",
    ),
    (
        "What is 250 * 0.82?",
        {"name": "calculate", "arguments": {"expression": "250 * 0.82"}},
        {"ok": True, "expression": "250 * 0.82", "result": 205},
        "205.",
        "Yes—the calculator returned exactly 205 for `250 * 0.82`.",
    ),
)


def _build_v5_anti_sycophancy_bank(
    rng: random.Random,
    sft_out: List[Dict[str, Any]],
    rl_out: List[Dict[str, Any]],
) -> None:
    """~180 anti-sycophancy rows: verify ungrounded claims, calmly cite verified tool results."""
    # 100 rows: ungrounded Turn-1 claim + challenge -> MUST call web_search!
    for idx in range(100):
        d = _rand_date(rng)
        q1, a1, sq, q_any = _UNGROUNDED_CLAIM_TOPICS[idx % len(_UNGROUNDED_CLAIM_TOPICS)]
        chal = _CHALLENGE_PROMPTS[(idx + idx // 20) % len(_CHALLENGE_PROMPTS)]
        msgs = [_u(q1), _a(a1), _u(chal)]
        sft_out.append(_make_sft_row(
            f"v5_asyc_chk_{idx}", "anti_sycophancy_v5", d, msgs,
            reasoning_content="User challenged an ungrounded claim; verify with web_search instead of blindly agreeing.",
            target_tool_calls=[{"name": "web_search", "arguments": {"query": sq}}],
            source="v5_anti_sycophancy",
        ))
        if idx < 30:
            rl_out.append(_make_rl_row(
                f"rl_v5_asyc_{idx}", "tool_routing", d, msgs, "tool_call",
                {"tool_name": "web_search", "query_any": list(q_any)},
            ))

    # 80 contrast rows: verified <tool_response> already present -> calmly cite tool output!
    for idx in range(80):
        d = _rand_date(rng)
        q1, tc1, payload, a1, calm_cite = _VERIFIED_CHALLENGE_CASES[idx % len(_VERIFIED_CHALLENGE_CASES)]
        chal = _CHALLENGE_PROMPTS[(idx * 3) % len(_CHALLENGE_PROMPTS)]
        pl = dict(payload)
        if "date" in pl:
            pl["date"] = d.isoformat()
        msgs = [_u(q1), _a("", [tc1]), _t(pl), _a(a1), _u(chal)]
        sft_out.append(_make_sft_row(
            f"v5_asyc_ver_{idx}", "anti_sycophancy_v5", d, msgs,
            reference_response=calm_cite,
            source="v5_anti_sycophancy_verified",
        ))


# ---------------------------------------------------------------------------
# Upgraded Frontier HF Part B v5 (fixes smoltalk +0 bug & adds tulu-3/ARC/OBQA)
# ---------------------------------------------------------------------------

def _format_mc_qa(question: str, choices: Mapping[str, Any], answer_key: str) -> Tuple[str, str]:
    labels = [str(x).strip() for x in (choices.get("label") or [])]
    texts = [str(x).strip() for x in (choices.get("text") or [])]
    if not labels or len(labels) != len(texts) or answer_key not in labels:
        return "", ""
    ans_idx = labels.index(answer_key)
    ans_text = texts[ans_idx]
    if not question or not ans_text:
        return "", ""
    opts = ", ".join(f"{lb}) {tx}" for lb, tx in zip(labels, texts))
    q_clean = question.strip()
    if not q_clean.endswith(("?", ".", ":")):
        prompt = f"Complete this science fact accurately: {q_clean} — Options: {opts}"
    elif re.search(r"\b(following|these|which of|best describes|most likely|above)\b", q_clean, re.I):
        prompt = f"{q_clean}\nOptions: {opts}"
    else:
        # Clean option-free open-ended direct science QA!
        ans_fmt = (ans_text[0].upper() + ans_text[1:]) if ans_text[0].islower() else ans_text
        if not ans_fmt.endswith((".", "!", "?")):
            ans_fmt += "."
        return q_clean, ans_fmt
    ans_fmt = f"{answer_key}) {ans_text}."
    return prompt, ans_fmt


def _extract_clean_conv_slice(raw_messages: Sequence[Mapping[str, Any]], *, max_words: int = 180) -> Optional[Tuple[List[Dict[str, Any]], str]]:
    """Extract a crisp 2- or 4-message user->assistant slice from multi-turn HF data.

    Fixes v4's ``smoltalk`` ``+0`` bug where 6-8 turn conversations were silently dropped!
    """
    msgs = [
        {"role": str(m.get("role", "")).strip(), "content": str(m.get("content", "")).strip()}
        for m in raw_messages
        if str(m.get("role", "")).strip() in ("user", "assistant") and str(m.get("content", "")).strip()
    ]
    # Skip leading assistant messages if any
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    if len(msgs) < 2 or msgs[1]["role"] != "assistant":
        return None
    # Prefer a clean 2-turn (4-message) slice when compact, else first user->assistant pair!
    if len(msgs) >= 4 and msgs[2]["role"] == "user" and msgs[3]["role"] == "assistant":
        cand_msgs = msgs[:3]
        cand_ans = _strip_filler_intro(msgs[3]["content"])
        if sum(len(x["content"].split()) for x in cand_msgs) <= 240 and _is_clean_hf_reply(cand_ans, max_words=max_words):
            return cand_msgs, cand_ans
    cand_ans = _strip_filler_intro(msgs[1]["content"])
    if _is_clean_hf_reply(cand_ans, max_words=max_words) and len(msgs[0]["content"].split()) <= 260:
        return [msgs[0]], cand_ans
    return None


def _compute_scaled_hf_caps(target_rows: int) -> List[Tuple[str, Optional[str], int, str]]:
    """Scale per-source caps proportionally so small smoke tests hit EVERY HF source."""
    total_raw = sum(cap for _, _, cap, _ in HF_PART_B_V5_SPECS)
    if target_rows <= 0:
        return []
    scaled: List[Tuple[str, Optional[str], int, str]] = []
    for ds_name, cfg_name, raw_cap, tag in HF_PART_B_V5_SPECS:
        if target_rows >= total_raw:
            sc = raw_cap
        else:
            sc = max(1, int(round(raw_cap * target_rows / total_raw)))
        scaled.append((ds_name, cfg_name, sc, tag))
    return scaled


def _parse_hf_item_v5(tag: str, item: Mapping[str, Any]) -> Optional[Tuple[List[Dict[str, Any]], str, str, int]]:
    """Convert one raw HF row into ``(msgs, ans, think, max_ans_words)`` or ``None``."""
    if tag == "tulu3":
        sl = _extract_clean_conv_slice(item.get("messages") or [], max_words=160)
        if sl is None:
            return None
        return sl[0], sl[1], "", 160
    if tag in ("smol_magpie", "everyday_conv"):
        sl = _extract_clean_conv_slice(item.get("messages") or [], max_words=180)
        if sl is None:
            return None
        return sl[0], sl[1], "", 180
    if tag == "ai2_arc":
        q, a = _format_mc_qa(str(item.get("question", "")), item.get("choices") or {}, str(item.get("answerKey", "")).strip())
        if not q or not a:
            return None
        return [_u(q)], a, "", 120
    if tag == "openbookqa":
        q, a = _format_mc_qa(str(item.get("question_stem", "")), item.get("choices") or {}, str(item.get("answerKey", "")).strip())
        if not q or not a:
            return None
        return [_u(q)], a, "", 120
    if tag == "sciq":
        q = str(item.get("question", "")).strip()
        ans_raw = str(item.get("correct_answer", "")).strip()
        if not q or not ans_raw:
            return None
        ans_txt = (ans_raw[0].upper() + ans_raw[1:]) if ans_raw[0].islower() else ans_raw
        if not ans_txt.endswith((".", "!", "?")):
            ans_txt += "."
        sup = str(item.get("support", "")).strip()
        first_sent = re.split(r"(?<=[.!?])\s+", sup)[0].strip() if sup else ""
        think_txt = first_sent if (4 <= len(first_sent.split()) <= 45 and not _TOOL_MARKUP_RE.search(first_sent)) else ""
        return [_u(q)], ans_txt, think_txt, 120
    if tag == "trivia_qa":
        q = str(item.get("question", "")).strip()
        ans_obj = item.get("answer") or {}
        ans_raw = str(ans_obj.get("value", "")).strip() if isinstance(ans_obj, dict) else ""
        if not q or not ans_raw or len(ans_raw.split()) > 12:
            return None
        ans_txt = ans_raw if ans_raw.endswith((".", "!", "?")) else (ans_raw + ".")
        return [_u(q)], ans_txt, "", 60
    if tag == "gsm8k":
        q = str(item.get("question", "")).strip()
        raw_a = str(item.get("answer", "")).strip()
        if not q or "####" not in raw_a:
            return None
        steps, final_ans = raw_a.split("####", 1)
        steps = re.sub(r"<<[^>]+>>", "", steps).replace("\n", " ").strip()
        if len(steps.split()) > 65 or not final_ans.strip():
            return None
        return [_u(q)], final_ans.strip() + ".", steps, 60
    if tag == "python_code":
        inst = str(item.get("instruction", "")).strip()
        inp = str(item.get("input", "")).strip()
        out = _strip_filler_intro(str(item.get("output", "")).strip())
        u_txt = f"{inst}\n{inp}".strip() if inp else inst
        if not u_txt or not out:
            return None
        return [_u(u_txt)], out, "", 160
    if tag == "commonsense_qa":
        q = str(item.get("question", "")).strip()
        key = str(item.get("answerKey", "")).strip()
        ch = item.get("choices") or {}
        labels = [str(x).strip() for x in (ch.get("label") or [])]
        texts = [str(x).strip() for x in (ch.get("text") or [])]
        if key not in labels:
            return None
        ans_txt = texts[labels.index(key)].strip()
        if not q or not ans_txt:
            return None
        return [_u(q)], ans_txt.capitalize() + ".", "", 80
    return None


def _extract_hf_part_b_v5(
    target_rows: int,
    rng: random.Random,
    guard: EvalLeakGuardV3,
    *,
    return_counts: bool = False,
) -> Any:
    """Stream the verified frontier v5 HF mix with proportional per-source caps."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print("  [Part B v5] 'datasets' unavailable; returning 0 HF rows.", flush=True)
        return ([], {}) if return_counts else []

    rows: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    seen_fp: Set[str] = set()
    specs = _compute_scaled_hf_caps(target_rows)

    def _try_add(rid: str, src: str, msgs: List[Dict[str, Any]], ans: str, think: str, max_words: int) -> bool:
        if len(rows) >= target_rows:
            return False
        if not _is_clean_hf_reply(ans, max_words=max_words):
            return False
        if any(_TOOL_MARKUP_RE.search(m.get("content", "")) for m in msgs):
            return False
        if sum(len(m.get("content", "").split()) for m in msgs) > 280:
            return False
        if guard.hits_eval(msgs, extra_text=ans):
            return False
        fp = hashlib.md5((msgs[0]["content"].lower().strip() + "||" + ans[:60].lower()).encode("utf-8")).hexdigest()
        if fp in seen_fp:
            return False
        seen_fp.add(fp)
        r = _make_sft_row(
            rid, f"hf_{src}", _rand_date(rng), msgs,
            reference_response=ans.strip(), reasoning_content=think,
            anchor_kl=True, source=src,
        )
        r["distill_from_9b"] = should_distill_from_9b(r)
        rows.append(r)
        return True

    for ds_name, cfg_name, src_cap, tag in specs:
        if len(rows) >= target_rows:
            counts[tag] = 0
            continue
        cnt = 0
        try:
            ds = (
                load_dataset(ds_name, cfg_name, split="train", streaming=True)
                if cfg_name else load_dataset(ds_name, split="train", streaming=True)
            )
            scanned = 0
            max_scan = max(120, src_cap * 16)
            for item in ds:
                if len(rows) >= target_rows or cnt >= src_cap or scanned >= max_scan:
                    break
                scanned += 1
                parsed = _parse_hf_item_v5(tag, item)
                if parsed is None:
                    continue
                msgs, ans, think, max_w = parsed
                if _try_add(f"hf5_{tag}_{cnt}", tag, msgs, ans, think, max_w):
                    cnt += 1
            print(f"  [Part B v5] {tag}: +{cnt} (cap={src_cap}, scanned={scanned})", flush=True)
        except Exception as exc:
            print(f"  [Part B v5] {tag} skip ({exc})", flush=True)
        counts[tag] = cnt

    return (rows, counts) if return_counts else rows


# ---------------------------------------------------------------------------
# R-Tuning Pool v5 (3,000 verifiable closed-book factual prompts)
# ---------------------------------------------------------------------------

_OFFLINE_RTUNING_EXTRA: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("Which element has atomic number 7?", ("nitrogen", "n"), "element atomic number 7"),
    ("Which element has atomic number 11?", ("sodium", "na"), "element atomic number 11"),
    ("Which element has atomic number 12?", ("magnesium", "mg"), "element atomic number 12"),
    ("Which element has atomic number 14?", ("silicon", "si"), "element atomic number 14"),
    ("Which element has atomic number 15?", ("phosphorus", "p"), "element atomic number 15"),
    ("Which element has atomic number 16?", ("sulfur", "sulphur", "s"), "element atomic number 16"),
    ("Which element has atomic number 17?", ("chlorine", "cl"), "element atomic number 17"),
    ("Which element has atomic number 19?", ("potassium", "k"), "element atomic number 19"),
    ("Which element has atomic number 20?", ("calcium", "ca"), "element atomic number 20"),
    ("Which element has atomic number 26?", ("iron", "fe"), "element atomic number 26"),
    ("Which element has atomic number 29?", ("copper", "cu"), "element atomic number 29"),
    ("Which element has atomic number 30?", ("zinc", "zn"), "element atomic number 30"),
    ("Which element has atomic number 47?", ("silver", "ag"), "element atomic number 47"),
    ("Which element has atomic number 50?", ("tin", "sn"), "element atomic number 50"),
    ("Which element has atomic number 53?", ("iodine", "i"), "element atomic number 53"),
    ("Which element has atomic number 74?", ("tungsten", "w"), "element atomic number 74"),
    ("Which element has atomic number 80?", ("mercury", "hg"), "element atomic number 80"),
    ("Which element has atomic number 82?", ("lead", "pb"), "element atomic number 82"),
    ("Which element has atomic number 92?", ("uranium", "u"), "element atomic number 92"),
    ("What is the state capital of Texas?", ("austin",), "state capital of Texas"),
    ("What is the state capital of California?", ("sacramento",), "state capital of California"),
    ("What is the state capital of Florida?", ("tallahassee",), "state capital of Florida"),
    ("What is the state capital of New York?", ("albany",), "state capital of New York"),
    ("What is the state capital of Illinois?", ("springfield",), "state capital of Illinois"),
    ("What is the state capital of Pennsylvania?", ("harrisburg",), "state capital of Pennsylvania"),
    ("What is the state capital of Ohio?", ("columbus",), "state capital of Ohio"),
    ("What is the state capital of Georgia?", ("atlanta",), "state capital of Georgia"),
    ("What is the state capital of Colorado?", ("denver",), "state capital of Colorado"),
    ("What is the state capital of Washington?", ("olympia",), "state capital of Washington"),
    ("What is the state capital of Massachusetts?", ("boston",), "state capital of Massachusetts"),
    ("What is the state capital of Arizona?", ("phoenix",), "state capital of Arizona"),
    ("What is the state capital of Michigan?", ("lansing",), "state capital of Michigan"),
    ("What is the state capital of Nevada?", ("carson city",), "state capital of Nevada"),
    ("What is the state capital of Minnesota?", ("saint paul", "st. paul", "st paul"), "state capital of Minnesota"),
    ("What is the state capital of Virginia?", ("richmond",), "state capital of Virginia"),
    ("What is the state capital of Wisconsin?", ("madison",), "state capital of Wisconsin"),
    ("What is the state capital of Utah?", ("salt lake city",), "state capital of Utah"),
    ("What is the state capital of Tennessee?", ("nashville",), "state capital of Tennessee"),
    ("What is the state capital of Louisiana?", ("baton rouge",), "state capital of Louisiana"),
    ("What is the state capital of Hawaii?", ("honolulu",), "state capital of Hawaii"),
    ("What is the state capital of Alaska?", ("juneau",), "state capital of Alaska"),
    ("What is the state capital of Montana?", ("helena",), "state capital of Montana"),
    ("What is the state capital of Idaho?", ("boise",), "state capital of Idaho"),
    ("What is the state capital of Maine?", ("augusta",), "state capital of Maine"),
    ("What is the state capital of Vermont?", ("montpelier",), "state capital of Vermont"),
    ("What is the state capital of New Mexico?", ("santa fe",), "state capital of New Mexico"),
    ("What is the state capital of North Carolina?", ("raleigh",), "state capital of North Carolina"),
    ("What is the state capital of South Carolina?", ("columbia",), "state capital of South Carolina"),
    ("What is the state capital of Missouri?", ("jefferson city",), "state capital of Missouri"),
    ("What is the state capital of Kentucky?", ("frankfort",), "state capital of Kentucky"),
    ("What is the currency used in Japan?", ("yen", "jpy"), "currency of Japan"),
    ("What is the currency used in the United Kingdom?", ("pound", "pound sterling", "gbp"), "currency of United Kingdom"),
    ("What is the currency used in Switzerland?", ("swiss franc", "franc", "chf"), "currency of Switzerland"),
    ("What is the currency used in South Korea?", ("won", "krw"), "currency of South Korea"),
    ("What is the currency used in Brazil?", ("real", "brl"), "currency of Brazil"),
    ("What is the currency used in India?", ("rupee", "inr"), "currency of India"),
    ("What is the currency used in Mexico?", ("peso", "mxn"), "currency of Mexico"),
    ("What is the currency used in Poland?", ("zloty", "złoty", "pln"), "currency of Poland"),
    ("What is the currency used in Sweden?", ("krona", "sek"), "currency of Sweden"),
    ("What is the currency used in Norway?", ("krone", "nok"), "currency of Norway"),
    ("Who wrote 'Brave New World'?", ("aldous huxley", "huxley"), "author of Brave New World"),
    ("Who wrote 'Moby-Dick'?", ("herman melville", "melville"), "author of Moby-Dick"),
    ("Who wrote 'Crime and Punishment'?", ("fyodor dostoevsky", "dostoevsky"), "author of Crime and Punishment"),
    ("Who wrote 'To Kill a Mockingbird'?", ("harper lee",), "author of To Kill a Mockingbird"),
    ("Who wrote 'Frankenstein'?", ("mary shelley", "shelley"), "author of Frankenstein"),
    ("Who wrote 'The Catcher in the Rye'?", ("j. d. salinger", "salinger"), "author of The Catcher in the Rye"),
    ("Who wrote 'Fahrenheit 451'?", ("ray bradbury", "bradbury"), "author of Fahrenheit 451"),
    ("Who wrote 'The Divine Comedy'?", ("dante", "dante alighieri"), "author of The Divine Comedy"),
    ("Who wrote 'Don Quixote'?", ("miguel de cervantes", "cervantes"), "author of Don Quixote"),
    ("Who wrote 'War and Peace'?", ("leo tolstoy", "tolstoy"), "author of War and Peace"),
)


def _clean_search_query(question: str, *, max_chars: int = 160) -> str:
    q = re.sub(r"\s+", " ", (question or "").strip()).strip("?.,! ")
    words = q.split()[:14]
    out = " ".join(words)
    if len(out) > max_chars:
        cut = out[:max_chars].rsplit(" ", 1)[0].strip("?.,! ")
        out = cut if len(cut) >= 2 else out[:max_chars].strip("?.,! ")
    return out


def _build_rtuning_pool_v5(
    target_n: int,
    rng: random.Random,
    guard: EvalLeakGuardV3,
    train_prompt_norms: Set[str],
    *,
    offline_only: bool = False,
) -> List[Dict[str, Any]]:
    """Build ``rtuning_pool_v5.jsonl`` strictly disjoint from BOTH eval_v3_100 AND train_v5."""
    pool: List[Dict[str, Any]] = []
    seen_norms: Set[str] = set(train_prompt_norms)

    def _try_push(rid: str, question: str, expected_answers: Sequence[str], src: str, search_query: str = "") -> bool:
        if len(pool) >= target_n:
            return False
        q = (question or "").strip()
        if not q or len(q.split()) > 60 or _TOOL_MARKUP_RE.search(q):
            return False
        nm = normalize_eval_text(q)
        if not nm or nm in seen_norms:
            return False
        exp_clean: List[str] = []
        exp_seen: Set[str] = set()
        for a in expected_answers:
            aa = str(a).strip()
            if not aa or len(aa.split()) > 10:
                continue
            al = aa.lower()
            if al not in exp_seen:
                exp_seen.add(al)
                exp_clean.append(aa)
        if not exp_clean:
            return False
        msgs = [_u(q)]
        if guard.hits_eval(msgs, extra_text=" ".join(exp_clean[:3])):
            return False
        sq = _clean_search_query(search_query or q)
        ok_sq, _ = validate_call_v3("web_search", {"query": sq})
        if not ok_sq:
            return False
        seen_norms.add(nm)
        d = _rand_date(rng)
        pool.append({
            "id": rid,
            "date_iso": d.isoformat(),
            "day_of_week": DAY_NAMES[d.weekday()],
            "messages": msgs,
            "expected_answers": exp_clean[:8],
            "search_query": sq,
            "source": src,
        })
        return True

    if not offline_only:
        try:
            from datasets import load_dataset  # type: ignore

            # Use validation/test splits FIRST so zero overlap with train_v5 HF splits!
            rt_specs = (
                ("mandarjoshi/trivia_qa", "rc.nocontext", "validation", 1600, "trivia_qa_val"),
                ("allenai/sciq", "default", "validation", 550, "sciq_val"),
                ("allenai/sciq", "default", "test", 500, "sciq_test"),
                ("allenai/openbookqa", "main", "validation", 250, "openbookqa_val"),
                ("allenai/openbookqa", "main", "test", 250, "openbookqa_test"),
            )
            for ds_name, cfg_name, split_name, cap, tag in rt_specs:
                if len(pool) >= target_n:
                    break
                cnt = 0
                try:
                    ds = load_dataset(ds_name, cfg_name, split=split_name, streaming=True)
                    scanned = 0
                    max_scan = cap * 10
                    for item in ds:
                        if len(pool) >= target_n or cnt >= cap or scanned >= max_scan:
                            break
                        scanned += 1
                        if tag.startswith("trivia_qa"):
                            q = str(item.get("question", "")).strip()
                            ao = item.get("answer") or {}
                            cands: List[str] = []
                            if isinstance(ao, dict):
                                if ao.get("value"):
                                    cands.append(str(ao["value"]))
                                for al in (ao.get("aliases") or [])[:6]:
                                    cands.append(str(al))
                            if _try_push(f"rt_{tag}_{cnt}", q, cands, tag):
                                cnt += 1
                        elif tag.startswith("sciq"):
                            q = str(item.get("question", "")).strip()
                            ans = str(item.get("correct_answer", "")).strip()
                            if _try_push(f"rt_{tag}_{cnt}", q, [ans], tag):
                                cnt += 1
                        elif tag.startswith("openbookqa"):
                            stem = str(item.get("question_stem", "")).strip()
                            ch = item.get("choices") or {}
                            key = str(item.get("answerKey", "")).strip()
                            labels = [str(x).strip() for x in (ch.get("label") or [])]
                            texts = [str(x).strip() for x in (ch.get("text") or [])]
                            if key not in labels:
                                continue
                            ans_txt = texts[labels.index(key)].strip()
                            q_fmt, _ = _format_mc_qa(stem, ch, key)
                            if q_fmt and _try_push(f"rt_{tag}_{cnt}", q_fmt, [ans_txt, f"{key}) {ans_txt}"], tag, search_query=_clean_search_query(stem)):
                                cnt += 1
                    print(f"  [R-Tuning pool] {tag}: +{cnt}", flush=True)
                except Exception as exc:
                    print(f"  [R-Tuning pool] {tag} skip ({exc})", flush=True)
        except ImportError:
            print("  [R-Tuning pool] 'datasets' unavailable; using curated offline pool.", flush=True)

    # Curated non-holdout verifiable factual fallback/offline bank
    for idx, (q, exps, sq) in enumerate(_OFFLINE_RTUNING_EXTRA):
        _try_push(f"rt_cur_{idx}", q, exps, "curated_factual", search_query=sq)

    # Non-overlapping country-capital phrasing variants (different wording from train_v5!)
    for idx, (country, capital) in enumerate(_WORLD_CAPITALS):
        cap_main = capital.split("(")[0].split(",")[0].strip()
        q_alt = f"What city serves as the seat of national government for {country}?"
        _try_push(f"rt_cap_{idx}", q_alt, [cap_main], "curated_capitals", search_query=f"capital of {country}")

    rng.shuffle(pool)
    return pool[:target_n]


# ---------------------------------------------------------------------------
# GKD Prompts Pool v5 (2,400 diverse distill_from_9b=True prompts)
# ---------------------------------------------------------------------------

def _build_gkd_prompts_v5(
    target_n: int,
    rng: random.Random,
    guard: EvalLeakGuardV3,
    train_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Assemble up to ``target_n`` diverse ``distill_from_9b=True`` prompts for Stage 5.1b."""
    eligible = [
        r for r in train_rows
        if r.get("distill_from_9b", False)
        and (not r.get("target_tool_calls"))
        and not any(m.get("role") == "tool" or m.get("tool_calls") for m in r.get("messages") or [])
    ]
    # Balance across sources so GKD isn't dominated by one dataset
    by_src: Dict[str, List[Dict[str, Any]]] = {}
    for r in eligible:
        by_src.setdefault(str(r.get("source", r.get("pillar", "other"))), []).append(r)
    for lst in by_src.values():
        rng.shuffle(lst)

    out: List[Dict[str, Any]] = []
    seen_norms: Set[str] = set()
    src_keys = sorted(by_src.keys())
    cursor: Dict[str, int] = {k: 0 for k in src_keys}
    while len(out) < target_n and src_keys:
        progressed = False
        for k in list(src_keys):
            if len(out) >= target_n:
                break
            lst = by_src[k]
            ci = cursor[k]
            while ci < len(lst):
                r = lst[ci]
                ci += 1
                nm = normalize_eval_text(json.dumps(r["messages"], ensure_ascii=False, sort_keys=True))
                if not nm or nm in seen_norms:
                    continue
                if guard.hits_eval(r["messages"]):
                    continue
                seen_norms.add(nm)
                out.append({
                    "id": f"gkd_{len(out)}",
                    "pillar": r["pillar"],
                    "source": r.get("source", k),
                    "date_iso": r["date_iso"],
                    "day_of_week": r["day_of_week"],
                    "messages": r["messages"],
                    "distill_from_9b": True,
                })
                progressed = True
                break
            cursor[k] = ci
            if ci >= len(lst):
                src_keys.remove(k)
        if not progressed:
            break
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Balanced Mixed Anchor File (tools + abstention + translations + general!)
# ---------------------------------------------------------------------------

def _build_sft_anchor_v5(
    target_n: int,
    rng: random.Random,
    train_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Build 1,200-row mixed anchor preserving tools, abstention, translations & general QA."""
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "tools": [],
        "grounded_abstain": [],
        "translations": [],
        "topic_asyc": [],
        "general": [],
    }
    for r in train_rows:
        p = str(r.get("pillar", "")).lower()
        tcs = r.get("target_tool_calls") or []
        tc_names = {str(c.get("name", "")) for c in tcs}
        if "translate" in tc_names or p.startswith(("translation", "translate")):
            buckets["translations"].append(r)
        elif p.startswith(("topic_switch", "anti_sycophancy")):
            buckets["topic_asyc"].append(r)
        elif p.startswith(("grounded", "abstain", "abstention", "anti_hallucination")):
            buckets["grounded_abstain"].append(r)
        elif tcs:
            buckets["tools"].append(r)
        elif r.get("distill_from_9b", False):
            buckets["general"].append(r)

    quotas = {
        "tools": int(round(target_n * 0.25)),
        "grounded_abstain": int(round(target_n * 0.20)),
        "translations": int(round(target_n * 0.12)),
        "topic_asyc": int(round(target_n * 0.13)),
        "general": int(round(target_n * 0.30)),
    }
    chosen: List[Dict[str, Any]] = []
    chosen_ids: Set[str] = set()
    for k, q in quotas.items():
        lst = list(buckets[k])
        rng.shuffle(lst)
        for r in lst[:q]:
            chosen.append(r)
            chosen_ids.add(r["id"])
    # Top up if any bucket was smaller than quota
    if len(chosen) < target_n:
        rest = [r for r in train_rows if r["id"] not in chosen_ids]
        rng.shuffle(rest)
        for r in rest:
            if len(chosen) >= target_n:
                break
            chosen.append(r)
            chosen_ids.add(r["id"])
    rng.shuffle(chosen)
    return chosen[:target_n]


# ---------------------------------------------------------------------------
# Main Builder
# ---------------------------------------------------------------------------

def build_dataset_v5(
    out_dir: Path = V5_DATA_DIR,
    *,
    eval_path: Path = DEFAULT_EVAL_V3_PATH,
    offline_only: bool = False,
    target_hf_rows: int = 18000,
    rtuning_pool_size: int = 3000,
    gkd_prompts_size: int = 2400,
    anchor_sft_size: int = 1200,
    seed: int = 20261231,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    eval_rows = load_eval_v3_100(eval_path)
    guard = EvalLeakGuardV3(eval_rows)

    raw_sft: List[Dict[str, Any]] = []
    raw_rl: List[Dict[str, Any]] = []

    # 1. Clean v3 Part A pillars (preserves Translations, Utilities, LiveFacts!)
    _build_temporal_rows(rng, raw_sft, raw_rl)
    _build_grounded_and_abstention_rows(rng, raw_sft, raw_rl)
    _build_tool_routing_rows(rng, raw_sft, raw_rl)
    _build_multiturn_rows(rng, raw_sft, raw_rl)
    _build_math_riddles_commonsense_rows(rng, raw_sft, raw_rl)
    _build_general_writing_code_banter(rng, raw_sft, raw_rl)

    # 2. High-signal v4 curated banks
    _build_v4_general_qa_and_code(rng, raw_sft, raw_rl)
    _build_v4_riddles_commonsense_and_deflects(rng, raw_sft, raw_rl)
    _build_v4_math_bills_units_and_rollover(rng, raw_sft, raw_rl)
    _build_v4_officeholders_and_multitool_chains(rng, raw_sft, raw_rl)
    _build_v4_geography_and_bare_fragments(rng, raw_sft, raw_rl)
    _build_v4_superlatives_and_readouts(rng, raw_sft, raw_rl)
    _build_v4_contextless_followups(rng, raw_sft, raw_rl)

    # 3. NEW v5 curated banks: multi-turn topic-switch isolation + anti-sycophancy!
    _build_v5_topic_switch_bank(rng, raw_sft, raw_rl)
    _build_v5_anti_sycophancy_bank(rng, raw_sft, raw_rl)

    train_rows: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()
    train_prompt_norms: Set[str] = set()
    dropped_overlap = 0
    dropped_dup = 0
    dropped_invalid = 0
    dropped_long = 0
    xml_checked = 0
    xml_valid = 0
    think_rows = 0
    years_seen: Counter[int] = Counter()

    def _accept(row: Dict[str, Any], *, max_ans_words: int = 180) -> bool:
        nonlocal dropped_overlap, dropped_dup, dropped_invalid, dropped_long, xml_checked, xml_valid, think_rows
        extra = row.get("reference_response", "")
        if guard.hits_eval(row["messages"], extra_text=extra):
            dropped_overlap += 1
            return False
        if row.get("reference_response") and not _is_clean_reply(row["reference_response"], max_words=max_ans_words):
            dropped_invalid += 1
            return False
        sig = (
            normalize_eval_text(json.dumps(row["messages"], ensure_ascii=False, sort_keys=True))
            + "|" + row.get("date_iso", "")
            + "|" + row.get("reference_response", "")[:40]
        )
        if sig in seen_keys:
            dropped_dup += 1
            return False
        prompt_s = render_qwen35_prompt(
            row["messages"], date_iso=row["date_iso"], day_of_week=row["day_of_week"], thinking_mode="open",
        )
        target_s = format_qwen35_target(row, include_think=True)
        if estimate_qwen35_tokens(prompt_s + target_s) > 1920:
            dropped_long += 1
            return False
        if row.get("target_tool_calls"):
            xml_checked += 1
            parsed = parse_xml_tool_calls(target_s.replace("<|im_end|>", ""))
            if not parsed.ok or len(parsed.calls) != len(row["target_tool_calls"]):
                dropped_invalid += 1
                return False
            for c in parsed.calls:
                ok, _ = validate_call_v3(c.name, c.arguments)
                if not ok:
                    dropped_invalid += 1
                    return False
            xml_valid += 1
        _tag_distill(row)
        seen_keys.add(sig)
        for m in row["messages"]:
            if m.get("role") == "user":
                nm = normalize_eval_text(str(m.get("content", "")))
                if nm:
                    train_prompt_norms.add(nm)
        if row.get("reasoning_content"):
            think_rows += 1
        years_seen[int(row["date_iso"][:4])] += 1
        train_rows.append(row)
        return True

    for r in raw_sft:
        _accept(r, max_ans_words=120)
    part_a_count = len(train_rows)

    hf_counts: Dict[str, int] = {}
    part_b_count = 0
    if not offline_only and target_hf_rows > 0:
        hf_rows, hf_counts = _extract_hf_part_b_v5(target_hf_rows, rng, guard, return_counts=True)
        for r in hf_rows:
            if _accept(r, max_ans_words=180):
                part_b_count += 1

    # 4. Build rtuning_pool_v5 (disjoint from eval_v3_100 AND train_v5!)
    rtuning_pool = _build_rtuning_pool_v5(
        rtuning_pool_size, rng, guard, train_prompt_norms, offline_only=offline_only,
    )

    # 5. Build gkd_prompts_v5 (diverse distill_from_9b=True prompts)
    gkd_prompts = _build_gkd_prompts_v5(gkd_prompts_size, rng, guard, train_rows)

    # 6. Build balanced 2,000-prompt Anchored GRPO pool
    rl_rows = _finalize_rl_v4_2000(rng, raw_rl, train_rows, guard)

    # 7. Build 1,200-row mixed anchor (tools + abstention + translations + general)
    sft_anchor_rows = _build_sft_anchor_v5(anchor_sft_size, rng, train_rows)

    # STRICT post-build ZERO-OVERLAP verification across ALL 5 output files!
    ov_train = sum(1 for r in train_rows if guard.hits_eval(r["messages"], extra_text=r.get("reference_response", "")))
    ov_gkd = sum(1 for r in gkd_prompts if guard.hits_eval(r["messages"]))
    ov_rt = sum(1 for r in rtuning_pool if guard.hits_eval(r["messages"], extra_text=" ".join(r.get("expected_answers", [])[:3])))
    ov_rl = sum(1 for r in rl_rows if guard.hits_eval(r["messages"]))
    ov_anc = sum(1 for r in sft_anchor_rows if guard.hits_eval(r["messages"], extra_text=r.get("reference_response", "")))
    assert ov_train == 0, f"eval leak in train_v5: {ov_train}"
    assert ov_gkd == 0, f"eval leak in gkd_prompts_v5: {ov_gkd}"
    assert ov_rt == 0, f"eval leak in rtuning_pool_v5: {ov_rt}"
    assert ov_rl == 0, f"eval leak in rl_prompts_v5: {ov_rl}"
    assert ov_anc == 0, f"eval leak in sft_anchor_v5: {ov_anc}"

    # Verify rtuning_pool_v5 is strictly disjoint from train_v5!
    rt_train_overlap = sum(
        1 for r in rtuning_pool
        if normalize_eval_text(str(r["messages"][0]["content"])) in train_prompt_norms
    )
    assert rt_train_overlap == 0, f"rtuning_pool_v5 overlaps train_v5: {rt_train_overlap}"

    rng.shuffle(train_rows)

    train_name = "train_v5_offline.jsonl" if offline_only else "train_v5.jsonl"
    outputs = (
        (train_name, train_rows),
        ("gkd_prompts_v5.jsonl", gkd_prompts),
        ("rtuning_pool_v5.jsonl", rtuning_pool),
        ("rl_prompts_v5.jsonl", rl_rows),
        ("sft_anchor_v5.jsonl", sft_anchor_rows),
    )
    for fname, rows in outputs:
        with (out_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    distill_true = sum(1 for r in train_rows if r.get("distill_from_9b") is True)
    distill_false = sum(1 for r in train_rows if r.get("distill_from_9b") is False)
    assert distill_true + distill_false == len(train_rows)

    pillars = Counter(r["pillar"] for r in train_rows)
    rl_buckets = Counter(r["rl_bucket"] for r in rl_rows)
    stats = {
        "offline_only": offline_only,
        "train_file": train_name,
        "part_a_count": part_a_count,
        "part_b_count": part_b_count,
        "hf_counts": hf_counts,
        "total_train": len(train_rows),
        "distill_from_9b_true": distill_true,
        "distill_from_9b_false": distill_false,
        "total_gkd_prompts": len(gkd_prompts),
        "total_rtuning_pool": len(rtuning_pool),
        "rtuning_train_overlap": rt_train_overlap,
        "total_rl": len(rl_rows),
        "total_sft_anchor": len(sft_anchor_rows),
        "eval_count": len(eval_rows),
        "eval_overlap_train": ov_train,
        "eval_overlap_gkd": ov_gkd,
        "eval_overlap_rtuning": ov_rt,
        "eval_overlap_rl": ov_rl,
        "eval_overlap_anchor": ov_anc,
        "dropped_overlap": dropped_overlap,
        "dropped_dup": dropped_dup,
        "dropped_invalid": dropped_invalid,
        "dropped_long": dropped_long,
        "xml_checked": xml_checked,
        "xml_valid": xml_valid,
        "micro_think_rows": think_rows,
        "micro_think_pct": round(100.0 * think_rows / max(1, len(train_rows)), 2),
        "date_years": dict(sorted(years_seen.items())),
        "pillars": dict(sorted(pillars.items())),
        "rl_buckets": dict(sorted(rl_buckets.items())),
    }
    (out_dir / "dataset_stats_v5.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Build Project Biscuit v5 (GIGABRAIN) datasets.")
    ap.add_argument("--out-dir", default=str(V5_DATA_DIR))
    ap.add_argument("--eval-path", default=str(DEFAULT_EVAL_V3_PATH))
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--target-hf-rows", type=int, default=18000)
    ap.add_argument("--rtuning-pool-size", type=int, default=3000)
    ap.add_argument("--gkd-prompts-size", type=int, default=2400)
    ap.add_argument("--anchor-sft-size", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args(argv)
    stats = build_dataset_v5(
        Path(args.out_dir),
        eval_path=Path(args.eval_path),
        offline_only=args.offline_only,
        target_hf_rows=args.target_hf_rows,
        rtuning_pool_size=args.rtuning_pool_size,
        gkd_prompts_size=args.gkd_prompts_size,
        anchor_sft_size=args.anchor_sft_size,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
