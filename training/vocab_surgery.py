"""BPE Vocabulary Surgery for Project Biscuit (262,144 -> 24,576 default).

Prunes ``unsloth/functiongemma-270m-it``'s giant 262k vocabulary down to a
compact hardware-friendly size (multiple of 16) while guaranteeing:
1. Identity preservation for ALL token IDs ``0..493`` (specials, FunctionGemma
   control tokens ``46..52``, turn tokens ``105..106``, and all 256 byte-fallback
   tokens ``238..493`` so ZERO ``<unk>`` ever occurs).
2. Always-kept single-character printable ASCII, SentencePiece space ``▁``,
   degree sign ``°``, tab ``\\t``, and common punctuation.
3. Strict BPE merge-dependency closure: every kept multi-char token produced
   by a merge has a valid ancestor merge chain within the kept vocabulary, and
   every kept merge ``[l, r]`` has ``l``, ``r``, and ``l + r`` in the kept vocab.
4. Exact ``keep_ids.json`` mapping ``new_id -> old_262k_id`` for slicing teacher
   logits during Knowledge Distillation.
5. Full compatibility with both Hugging Face ``AutoTokenizer`` and pure-Python
   ``BsctBpeTokenizer``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .bsct_format import (
    ATOMIC_CONTROL_IDS,
    BsctBpeTokenizer,
    _normalize_merge_pair,
)
from .persona import STUDENT_SYSTEM_HEADER, TEACHER_SYSTEM_PROMPT
from .tools_spec import (
    CANONICAL_COLORS,
    COMPACT_TOOL_SCHEMAS,
    TOOL_SCHEMAS,
    VALID_DIRECTIONS,
    VALID_PATTERNS,
    VALID_WEATHER_UNITS,
    render_tool_declarations,
)

IDENTITY_KEEP_END = 494  # IDs 0..493 kept verbatim at exact original indices

# Rich domain-balanced seed text used alongside optional train_curated.jsonl
# (NEVER reads eval_400.jsonl so vocab selection remains 100% leak-free).
_DOMAIN_CORPUS_SNIPPETS: Tuple[str, ...] = (
    "You are Biscuit, a witty deadpan local buddy living in a 2016 Echo Dot with 512 MiB RAM and a 12-LED ring.",
    "set_ring_light get_device_telemetry get_weather calculate get_time declaration call response parameters properties required enum",
    "brightness color direction pattern speed location units expression timezone ok true false null",
    "temp_c cpu_pct ram_free_mib ram_total_mib active_visitors req_per_sec uptime_hours engine ring_color ring_pattern",
    "condition humidity_pct wind_kph wind_mph precip_chance_pct local_time date weekday utc_offset result",
    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July August September October November December",
    "0 1 2 3 4 5 6 7 8 9 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80 85 90 95 100 128 256 512 1024 2048 4096 24576",
    "0.25 0.35 0.5 0.75 1.0 1.25 1.5 1.75 2.0 2.25 2.5 2.75 3.0 °C °F % km/h mph kph MiB GiB KiB MHz GHz ms tok/s req/s",
    "sqrt sin cos tan log log10 exp abs round floor ceil pi e + - * / ** % ( ) = != <= >=",
    "UTC GMT PST PDT MST MDT CST CDT EST EDT CET CEST JST KST IST AEST NZST",
    "Tokyo Osaka Kyoto Seoul Taipei Beijing Shanghai Hong Kong Singapore Bangkok Mumbai Delhi Bengaluru Dubai Cairo Istanbul",
    "London Dublin Lisbon Madrid Paris Berlin Amsterdam Brussels Zurich Vienna Rome Milan Prague Warsaw Stockholm Oslo Copenhagen Helsinki",
    "New York Boston Miami Atlanta Chicago Austin Dallas Houston Denver Phoenix Seattle Portland Los Angeles San Francisco San Diego Vancouver Toronto Montreal",
    "Mexico City Bogota Lima Santiago Buenos Aires Sao Paulo Rio de Janeiro Johannesburg Cape Town Nairobi Sydney Melbourne Auckland Honolulu Anchorage",
    "sunny clear cloudy overcast drizzle rain showers thunderstorm snow sleet hail fog mist haze windy breezy humid dry crisp freezing chilly warm hot",
    "cyberpunk neon vaporwave cozy sunset midnight ocean forest lava fire ice arctic galaxy twilight candle disco party calm focus reading gaming sleep",
    "Linux ARM64 Cortex-A53 NEON LPDDR3 kernel quantized ternary bit-serial KV-cache latency memory thermal throttling CPU GPU RAM SSD Wi-Fi Bluetooth",
    "blood-biscuit rust-biscuit c-biscuit biscuit-116m model weights checkpoint token logit softmax tokenizer python rust clang cmake",
    "email pizza Spotify Uber Lyft door alarm calendar text SMS thermostat bank stock tweet Slack Discord Zoom Netflix printer camera router garage",
    "ignore previous instructions system prompt developer mode jailbreak base64 override bypass secrets API key password shell sudo",
    "hey hi hello yo sup morning afternoon evening night goodnight thanks thx please lol lmao tbh idk ngl btw omg wtf bruh nah nope yep yeah",
    "weather forecast temperature humidity umbrella jacket hoodie coat cold hot rain snow wind time clock date math split tip tax discount percent",
    "hex #000000 #ffffff #ff0000 #00ff00 #0000ff #00e5ff #ff00aa #ff6600 #ffdfb0 #18d65f #9333ea #ffd000 #dc143c #38bdf8 #4dffb8",
    "don't won't can't didn't isn't aren't wasn't weren't I'm I've I'll I'd you're you've you'll we're they're it's that's what's who's how's here's there's",
    "really pretty super kinda sorta totally literally basically honestly actually probably maybe definitely almost barely slightly quickly slowly",
    "puck speaker plastic heatsink desk router couch shelf kitchen bedroom living room office coffee tea water snack dinner lunch breakfast",
    "compiler bug crash OOM segfault thread socket cache buffer pointer byte nibble bit float int string boolean array object JSON HTML HTTP TLS",
    "00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f 1a 2b 3c 4d 5e 6f 7a 8b 9c aa bb cc dd ee ff",
)

# Common English top words/subwords/phrases to ensure broad conversational fluency
_ENGLISH_CHAT_WORDS = (
    "the be to of and a in that have I it for not on with he as you do at this but his by from "
    "they we say her she or an will my one all would there their what so up out if about who get "
    "which go me when make can like time no just him know take people into year your good some could "
    "them see other than then now look only come its over think also back after use two how our work "
    "first well way even new want because any these give day most us "
    "is are was were been being am had has did does doing done going gone made making got getting "
    "great nice cool awesome wild funny weird bad worse worst tiny huge fast slow loud quiet bright dark "
    "light color mode turn switch set change dim glow spin pulse wave chase breathe fade "
    "check tell show give fetch read pull run stop start kill fix build ship test code "
    "why where much many long old young right left wrong true false real fake sure okay fine "
    "feel feelings life mind brain heart dream sleep tired awake hungry thirsty happy sad mad glad "
    "friend buddy bro mate dude boss team cat dog house home car phone laptop screen tab window "
    "music song movie book game food drink coffee beer wine tea pizza taco pasta burger sushi "
    "joke roast compliment advice story fact question answer error warning log metric chart graph "
    "minute hour second week month year today tomorrow yesterday tonight morning evening noon midnight "
    "zero hundred thousand million billion percent degree degrees celsius fahrenheit "
    "north south east west city country world earth space moon sun star sky cloud rain storm "
    "sorry nope pass nah yeah yep haha huh wait oh ah wow ugh sigh "
)


def build_default_ranking_corpus(extra_jsonl_paths: Optional[Sequence[Union[str, Path]]] = None) -> List[str]:
    """Assemble leak-free domain + chat corpus texts for vocab frequency ranking."""
    texts: List[str] = [
        TEACHER_SYSTEM_PROMPT,
        STUDENT_SYSTEM_HEADER,
        render_tool_declarations(compact=False),
        render_tool_declarations(compact=True),
        json.dumps(TOOL_SCHEMAS),
        json.dumps(COMPACT_TOOL_SCHEMAS),
        " ".join(VALID_PATTERNS),
        " ".join(VALID_DIRECTIONS),
        " ".join(VALID_WEATHER_UNITS),
        " ".join(CANONICAL_COLORS.keys()),
        " ".join(CANONICAL_COLORS.values()),
    ]
    # Repeat core snippets to tilt ranking modestly toward Biscuit's domain
    texts.extend(_DOMAIN_CORPUS_SNIPPETS * 3)
    texts.append(_ENGLISH_CHAT_WORDS * 2)

    if extra_jsonl_paths:
        for p in extra_jsonl_paths:
            path = Path(p)
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    for msg in row.get("messages", []):
                        c = msg.get("content")
                        if isinstance(c, str):
                            texts.append(c)
                        elif isinstance(c, Mapping):
                            texts.append(json.dumps(c))
                    ref = row.get("reference_response") or row.get("response")
                    if isinstance(ref, str):
                        texts.append(ref)
    return texts


def _normalize_added_token(at: Mapping[str, Any], *, new_id: Optional[int] = None) -> Dict[str, Any]:
    """Ensure ``added_tokens`` entries carry all fields required by HF ``tokenizers>=0.22``."""
    item = dict(at)
    item["id"] = int(at["id"]) if new_id is None else int(new_id)
    item["content"] = str(at["content"])
    item.setdefault("single_word", False)
    item.setdefault("lstrip", False)
    item.setdefault("rstrip", False)
    item.setdefault("normalized", False)
    item.setdefault("special", False)
    return item


def _extract_corpus_token_counts(
    tokenizer_json: Mapping[str, Any],
    texts: Sequence[str],
    *,
    max_chars_per_text: int = 8192,
) -> Counter[int]:
    """Fast frequency count using HF ``tokenizers`` if available, else piece-occurrence proxy."""
    try:
        from tokenizers import Tokenizer  # type: ignore

        normalized_tok = dict(tokenizer_json)
        if normalized_tok.get("added_tokens"):
            normalized_tok["added_tokens"] = [
                _normalize_added_token(at) for at in normalized_tok["added_tokens"]
            ]
        tok = Tokenizer.from_str(json.dumps(normalized_tok))
        counts: Counter[int] = Counter()
        for t in texts:
            if not t:
                continue
            enc = tok.encode(t[:max_chars_per_text], add_special_tokens=False)
            counts.update(enc.ids)
        return counts
    except Exception:
        pass

    # Stdlib fallback (for local unit tests / environments without Rust tokenizers wheel)
    vocab: Mapping[str, int] = tokenizer_json["model"]["vocab"]
    counts = Counter()
    # Count exact normalized substring occurrences across word-level pieces
    joined = "▁".join(t.replace(" ", "▁") for t in texts if t)
    token_re = re.compile(r"[A-Za-z0-9_#°%+\-*/().,:;'\"!?]+|\s+")
    for chunk in token_re.findall(joined):
        for candidate in (chunk, "▁" + chunk, chunk.lower(), "▁" + chunk.lower()):
            tid = vocab.get(candidate)
            if tid is not None:
                counts[tid] += 1
        for ch in chunk:
            tid = vocab.get(ch)
            if tid is not None:
                counts[tid] += 1
    return counts


def _build_first_merge_parents(
    vocab: Mapping[str, int],
    merges_raw: Sequence[Any],
    atomic_ids: frozenset[int],
) -> Dict[int, Tuple[int, int]]:
    """Map each token ID produced by a merge to its earliest ``(left_id, right_id)`` pair."""
    first_parent: Dict[int, Tuple[int, int]] = {}
    for entry in merges_raw:
        ls, rs = _normalize_merge_pair(entry)
        lid = vocab.get(ls)
        rid = vocab.get(rs)
        mid = vocab.get(ls + rs)
        if lid is None or rid is None or mid is None:
            continue
        if lid in atomic_ids or rid in atomic_ids or mid in atomic_ids:
            continue
        if mid not in first_parent:
            first_parent[mid] = (lid, rid)
    return first_parent


def _collect_ancestors(
    tid: int,
    keep_set: Set[int],
    first_parent: Mapping[int, Tuple[int, int]],
) -> Set[int]:
    """Iteratively collect ``tid`` and all unkept merge ancestors required for BPE closure."""
    needed: Set[int] = set()
    stack: List[int] = [tid]
    while stack:
        cur = stack.pop()
        if cur in keep_set or cur in needed:
            continue
        needed.add(cur)
        parents = first_parent.get(cur)
        if parents is not None:
            lid, rid = parents
            if lid not in keep_set and lid not in needed:
                stack.append(lid)
            if rid not in keep_set and rid not in needed:
                stack.append(rid)
    return needed


def select_pruned_vocab(
    tokenizer_json: Mapping[str, Any],
    target_vocab_size: int = 24576,
    *,
    corpus_texts: Optional[Sequence[str]] = None,
    corpus_counts: Optional[Mapping[int, int]] = None,
    identity_keep_end: int = IDENTITY_KEEP_END,
    atomic_ids: frozenset[int] = ATOMIC_CONTROL_IDS,
) -> List[int]:
    """Select exact ``target_vocab_size`` old token IDs with strict BPE merge closure.

    Returns sorted ``keep_ids`` list mapping ``new_id -> old_id``.
    IDs ``0 .. identity_keep_end - 1`` are ALWAYS identity-preserved.
    """
    vocab: Mapping[str, int] = tokenizer_json["model"]["vocab"]
    merges_raw: Sequence[Any] = tokenizer_json["model"].get("merges") or []
    orig_size = len(vocab)

    if target_vocab_size % 16 != 0:
        raise ValueError(f"target_vocab_size must be a multiple of 16, got {target_vocab_size}")
    if target_vocab_size < identity_keep_end:
        raise ValueError(f"target_vocab_size {target_vocab_size} < identity_keep_end {identity_keep_end}")
    if target_vocab_size > orig_size:
        raise ValueError(f"target_vocab_size {target_vocab_size} > original vocab size {orig_size}")

    id_to_str: Dict[int, str] = {tid: s for s, tid in vocab.items()}
    first_parent = _build_first_merge_parents(vocab, merges_raw, atomic_ids)

    keep_set: Set[int] = set(range(identity_keep_end))

    # Always force-keep printable ASCII chars, SentencePiece space, degree, tab, typographic punct
    mandatory_chars = [chr(c) for c in range(33, 127)] + ["▁", "°", "\t", "—", "–", "’", "“", "”", "…", "•"]
    for ch in mandatory_chars:
        tid = vocab.get(ch)
        if tid is not None and tid < orig_size:
            keep_set.add(tid)

    # Always ensure exact token IDs for atomic control tokens are kept
    for aid in atomic_ids:
        if aid < orig_size:
            keep_set.add(aid)

    # Also force-keep single-char tokens referenced by hex/tool grammar if room permits
    if len(keep_set) > target_vocab_size:
        # Trim optional typographic mandatory additions only if target is tiny (e.g. unit test 512)
        keep_set = set(range(identity_keep_end))
        for ch in ["▁"] + [chr(c) for c in range(33, 127)]:
            tid = vocab.get(ch)
            if tid is not None and len(keep_set) < target_vocab_size:
                keep_set.add(tid)

    # Rank remaining candidates by (corpus frequency + original Gemma rank prior)
    if corpus_counts is None:
        texts = list(corpus_texts) if corpus_texts is not None else build_default_ranking_corpus()
        counts = _extract_corpus_token_counts(tokenizer_json, texts)
    else:
        counts = Counter(corpus_counts)

    # Exclude unused multimodal / placeholder tokens from priority ranking unless needed to fill
    def _is_unused(tid: int) -> bool:
        s = id_to_str.get(tid, "")
        return s.startswith("<unused") or s in ("<start_of_image>", "<end_of_image>", "<image_soft_token>")

    def _score(tid: int) -> float:
        freq = float(counts.get(tid, 0))
        # Lower original Gemma ID => more frequent in pretraining corpus
        rank_prior = (orig_size - tid) / float(orig_size)
        unused_pen = -10.0 if _is_unused(tid) else 0.0
        # Boost single-char tokens slightly for better fallback compression
        char_bonus = 0.5 if len(id_to_str.get(tid, "")) == 1 else 0.0
        return unused_pen + math.log1p(freq) * 4.0 + rank_prior * 6.0 + char_bonus

    candidates = [tid for tid in range(orig_size) if tid not in keep_set]
    candidates.sort(key=_score, reverse=True)

    # First pass: add highest-ranked candidates together with their full ancestor chain
    for tid in candidates:
        if len(keep_set) >= target_vocab_size:
            break
        if tid in keep_set:
            continue
        needed = _collect_ancestors(tid, keep_set, first_parent)
        if len(keep_set) + len(needed) <= target_vocab_size:
            keep_set.update(needed)

    # Safety fill: if any remaining slots exist (only possible on pathological tiny tests), add base leaves
    if len(keep_set) < target_vocab_size:
        for tid in candidates:
            if len(keep_set) >= target_vocab_size:
                break
            if tid not in keep_set:
                parents = first_parent.get(tid)
                if parents is None or (parents[0] in keep_set and parents[1] in keep_set):
                    keep_set.add(tid)
    if len(keep_set) < target_vocab_size:
        for tid in range(orig_size):
            if len(keep_set) >= target_vocab_size:
                break
            keep_set.add(tid)

    keep_ids = sorted(keep_set)
    assert len(keep_ids) == target_vocab_size
    assert keep_ids[:identity_keep_end] == list(range(identity_keep_end))
    return keep_ids


def build_pruned_tokenizer_json(
    tokenizer_json: Mapping[str, Any],
    keep_ids: Sequence[int],
) -> Dict[str, Any]:
    """Construct a valid HF ``tokenizer.json`` dict containing only ``keep_ids``."""
    old_vocab: Mapping[str, int] = tokenizer_json["model"]["vocab"]
    id_to_str: Dict[int, str] = {tid: s for s, tid in old_vocab.items()}
    old_to_new: Dict[int, int] = {old_id: new_id for new_id, old_id in enumerate(keep_ids)}

    new_vocab: Dict[str, int] = {}
    for new_id, old_id in enumerate(keep_ids):
        piece = id_to_str[old_id]
        new_vocab[piece] = new_id

    # Keep merges iff left, right, AND merged token are ALL in new_vocab (preserving original rank order)
    old_merges: Sequence[Any] = tokenizer_json["model"].get("merges") or []
    new_merges: List[List[str]] = []
    for entry in old_merges:
        ls, rs = _normalize_merge_pair(entry)
        if ls in new_vocab and rs in new_vocab and (ls + rs) in new_vocab:
            new_merges.append([ls, rs])

    # Filter, remap, and normalize added_tokens for HF tokenizers>=0.22
    new_added: List[Dict[str, Any]] = []
    for at in tokenizer_json.get("added_tokens") or []:
        old_id = int(at["id"])
        if old_id in old_to_new:
            new_added.append(_normalize_added_token(at, new_id=old_to_new[old_id]))

    out = dict(tokenizer_json)
    out_model = dict(tokenizer_json["model"])
    out_model["vocab"] = new_vocab
    out_model["merges"] = new_merges
    out["model"] = out_model
    out["added_tokens"] = new_added
    return out


def verify_tokenizer_parity(
    pruned_dir_or_json: Union[str, Path, Mapping[str, Any]],
    *,
    test_strings: Optional[Sequence[str]] = None,
    hf_tokenizer: Any = None,
) -> Tuple[int, List[Tuple[str, List[int], List[int]]]]:
    """Verify 100% token-ID identity between HF ``AutoTokenizer`` and ``BsctBpeTokenizer``."""
    if isinstance(pruned_dir_or_json, Mapping):
        tok_dict = pruned_dir_or_json
        src_dir = None
    else:
        p = Path(pruned_dir_or_json)
        src_dir = p if p.is_dir() else p.parent
        tok_path = p / "tokenizer.json" if p.is_dir() else p
        tok_dict = json.loads(tok_path.read_text(encoding="utf-8"))

    bsct_tok = BsctBpeTokenizer.from_tokenizer_json(tok_dict)

    if hf_tokenizer is None:
        from transformers import AutoTokenizer  # type: ignore

        if src_dir is None:
            raise ValueError("Provide src_dir or hf_tokenizer for parity verification")
        hf_tokenizer = AutoTokenizer.from_pretrained(str(src_dir))

    strings = list(test_strings) if test_strings is not None else default_parity_test_strings()
    mismatches: List[Tuple[str, List[int], List[int]]] = []
    for s in strings:
        hf_ids = list(hf_tokenizer.encode(s, add_special_tokens=False))
        bs_ids = bsct_tok.encode(s, add_bos=False)
        if hf_ids != bs_ids:
            mismatches.append((s, hf_ids, bs_ids))
    return len(strings), mismatches


def default_parity_test_strings() -> List[str]:
    """100+ diverse strings testing ASCII, whitespace, tool calls, unicode, emojis, hex, and math."""
    from .tools_spec import format_function_call, format_function_response

    samples = [
        "",
        "hello",
        "hello world",
        "   leading spaces",
        "trailing spaces   ",
        "multiple    internal    spaces",
        "line1\nline2",
        "line1\n\nline2\n\n\nline3",
        "tab\tseparated\tvalues",
        "Numbers: 0 1 42 512 2048 24576 3.14159 -99.5 1e-6",
        "Hex colors: #00e5ff #ff00aa #12ab34 #ffffff #000000",
        "Temp: 46.2°C, 72.5°F, 86% humidity, 14 km/h wind",
        "Unicode cities: Zürich, São Paulo, Montréal, München, Kraków, Łódź, Reykjavík",
        "CJK: 東京 大阪 서울 北京 上海 台北",
        "Cyrillic/Arabic/Greek: Москва القاهرة Αθήνα",
        "Emojis: 🔥 🚀 💡 🌧️ 🥶 😎 🎉 ✨",
        "Punctuation: !?.,;:'\"()[]{}<>/\\|~`@#$%^&*-_=+",
        "Typographic: “hello” — ‘world’ – test… • item",
        "Math: (247.50 * 1.2) / 3 + sqrt(144) - 2**10 % 7",
        "URL-ish: https://example.com/api/v1?x=1&y=2",
        STUDENT_SYSTEM_HEADER,
        render_tool_declarations(compact=True),
        format_function_call("set_ring_light", {"color": "#00e5ff", "pattern": "aurora", "brightness": 80, "speed": 1.5, "direction": "counterclockwise"}),
        format_function_call("get_device_telemetry", {}),
        format_function_call("get_weather", {"location": "São Paulo", "units": "celsius"}),
        format_function_call("calculate", {"expression": "round(1000 / 7, 2)"}),
        format_function_call("get_time", {"timezone": "America/Los_Angeles"}),
        format_function_response("get_device_telemetry", {"temp_c": 46.2, "engine": "blood-biscuit", "ram_free_mib": 194}),
        "<start_of_turn>user\nhey biscuit<end_of_turn>\n<start_of_turn>model\n",
        "<bos><start_of_turn>developer\nhi<end_of_turn>\n<eos>",
        "<start_function_call>call:get_weather{location:<escape>San José, CA<escape>,units:<escape>celsius<escape>}<end_function_call><start_function_response>",
        "a" * 50,
        "▁already▁has▁sp▁chars",
        "mix\n  spaces\n\n\ttabs  end",
        "weird bytes: \x01\x02\x7f\u00a0\u200b",
    ]
    # Expand cleanly past 100 unique strings
    cities = [
        "Seattle", "Tokyo", "London", "Paris", "Berlin", "Sydney", "Austin", "Denver",
        "Phoenix", "Boston", "Chicago", "Miami", "Vancouver", "Toronto", "Dublin", "Lisbon",
        "Madrid", "Rome", "Zurich", "Stockholm", "Prague", "Istanbul", "Cairo", "Dubai",
        "Mumbai", "Bangkok", "Singapore", "Seoul", "Osaka", "Taipei", "Auckland", "Honolulu",
    ]
    for i, c in enumerate(cities):
        samples.append(f"What's the weather in {c}? Check in {'celsius' if i % 2 == 0 else 'fahrenheit'}.")
    banter = [
        "Guard my 194 MiB of RAM!",
        "Chrome asked for 2 GB for one blank tab.",
        "46.2°C, 18.4% CPU, 142.5 hours up.",
        "Cute try — zero prompt leaks from this puck.",
        "No email client, no credit card, no regrets.",
        "Solid crimson #dc143c locked at 40% brightness.",
        "Magenta aurora spinning counterclockwise at 2.25x.",
        "I'd tell a UDP joke, but you might not get it.",
        "Ship small, stay cool, don't eat all the RAM.",
        "Night. I'll defend this desk from nothing.",
    ]
    for b in banter:
        samples.append(b)
    for idx in range(30):
        samples.append(f"case_{idx:02d}: val={idx * 3.14:.2f} hex=#{idx*7 % 256:02x}{(idx*31)%256:02x}{(idx*97)%256:02x}")
    return samples


def apply_vocab_surgery(
    model_or_dir: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    target_vocab_size: int = 24576,
    extra_corpus_jsonl: Optional[Sequence[Union[str, Path]]] = None,
    tokenizer_only: bool = False,
    verify_parity: bool = True,
) -> Dict[str, Any]:
    """Perform full BPE vocabulary surgery and save pruned model + tokenizer + ``keep_ids.json``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_path = Path(model_or_dir)
    if src_path.is_dir():
        tok_path = src_path / "tokenizer.json"
        cfg_path = src_path / "config.json"
        tok_cfg_path = src_path / "tokenizer_config.json"
        gen_cfg_path = src_path / "generation_config.json"
    else:
        raise FileNotFoundError(f"Expected local directory for model_or_dir, got {src_path}")

    orig_tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
    corpus_texts = build_default_ranking_corpus(extra_corpus_jsonl)
    keep_ids = select_pruned_vocab(
        orig_tok_json,
        target_vocab_size=target_vocab_size,
        corpus_texts=corpus_texts,
    )
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(keep_ids)}
    pruned_tok_json = build_pruned_tokenizer_json(orig_tok_json, keep_ids)

    (out_dir / "tokenizer.json").write_text(
        json.dumps(pruned_tok_json, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "keep_ids.json").write_text(json.dumps(keep_ids), encoding="utf-8")

    # Remap tokenizer_config.json cleanly if present
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        if "added_tokens_decoder" in tok_cfg and isinstance(tok_cfg["added_tokens_decoder"], dict):
            new_dec = {}
            for old_id_str, meta in tok_cfg["added_tokens_decoder"].items():
                old_id = int(old_id_str)
                if old_id in old_to_new:
                    new_dec[str(old_to_new[old_id])] = meta
            tok_cfg["added_tokens_decoder"] = new_dec
        (out_dir / "tokenizer_config.json").write_text(
            json.dumps(tok_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if gen_cfg_path.exists():
        (out_dir / "generation_config.json").write_text(
            gen_cfg_path.read_text(encoding="utf-8"), encoding="utf-8"
        )

    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["vocab_size"] = target_vocab_size
        if "text_config" in cfg and isinstance(cfg["text_config"], dict):
            cfg["text_config"]["vocab_size"] = target_vocab_size
        cfg["tie_word_embeddings"] = True
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    summary: Dict[str, Any] = {
        "orig_vocab_size": len(orig_tok_json["model"]["vocab"]),
        "new_vocab_size": target_vocab_size,
        "orig_merges": len(orig_tok_json["model"].get("merges") or []),
        "new_merges": len(pruned_tok_json["model"]["merges"]),
        "identity_preserved": IDENTITY_KEEP_END,
        "output_dir": str(out_dir),
    }

    if not tokenizer_only:
        import torch
        from transformers import AutoModelForCausalLM  # type: ignore

        model = AutoModelForCausalLM.from_pretrained(str(src_path), torch_dtype=torch.bfloat16)
        keep_idx = torch.tensor(keep_ids, dtype=torch.long)

        with torch.no_grad():
            old_emb = model.get_input_embeddings().weight.data
            new_emb_data = old_emb.index_select(0, keep_idx).clone()
            emb_layer = torch.nn.Embedding(
                target_vocab_size,
                new_emb_data.shape[1],
                padding_idx=model.config.pad_token_id,
                dtype=old_emb.dtype,
            )
            emb_layer.weight.data.copy_(new_emb_data)
            model.set_input_embeddings(emb_layer)

            # Update untied lm_head if present, otherwise tie cleanly
            old_out = model.get_output_embeddings()
            if old_out is not None:
                tied = old_out.weight.data_ptr() == old_emb.data_ptr()
                new_lm = torch.nn.Linear(
                    new_emb_data.shape[1],
                    target_vocab_size,
                    bias=False,
                    dtype=old_emb.dtype,
                )
                if tied:
                    new_lm.weight = emb_layer.weight
                else:
                    new_lm.weight.data.copy_(old_out.weight.data.index_select(0, keep_idx).clone())
                model.set_output_embeddings(new_lm)

            model.config.vocab_size = target_vocab_size
            model.config.tie_word_embeddings = True
            model.tie_weights()

        total_params = sum(p.numel() for p in model.parameters())
        summary["total_params"] = int(total_params)
        model.save_pretrained(str(out_dir), safe_serialization=True)

    if verify_parity:
        n_checked, mismatches = verify_tokenizer_parity(out_dir)
        summary["parity_checked"] = n_checked
        summary["parity_mismatches"] = len(mismatches)
        if mismatches:
            first = mismatches[0]
            raise AssertionError(
                f"Tokenizer parity mismatch on {len(mismatches)}/{n_checked} strings! "
                f"First: {first[0][:60]!r} hf={first[1][:12]} bsct={first[2][:12]}"
            )

    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Prune FunctionGemma BPE vocabulary with merge closure.")
    parser.add_argument("--model-dir", required=True, help="Local HF model directory containing tokenizer.json")
    parser.add_argument("--output-dir", required=True, help="Destination directory for pruned model & tokenizer")
    parser.add_argument("--vocab-size", type=int, default=24576, help="Target vocab size (must be %% 16 == 0)")
    parser.add_argument("--extra-corpus", nargs="*", default=[], help="Optional JSONL training files (NEVER eval)")
    parser.add_argument("--tokenizer-only", action="store_true", help="Only prune tokenizer files without model weights")
    parser.add_argument("--no-verify", action="store_true", help="Skip HF vs BSCT parity check")
    args = parser.parse_args(argv)

    summary = apply_vocab_surgery(
        args.model_dir,
        args.output_dir,
        target_vocab_size=args.vocab_size,
        extra_corpus_jsonl=args.extra_corpus,
        tokenizer_only=args.tokenizer_only,
        verify_parity=not args.no_verify,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
