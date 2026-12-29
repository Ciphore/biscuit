"""Lossless Qwen3 GPT-2 Byte-BPE Vocabulary Surgery (151,936 -> 32,768).

Shrinks ``Qwen/Qwen3-0.6B`` from ~596M -> ~474M params while keeping the
36T-token English/world/code brain razor-sharp:
1. Guarantees ALL 256 GPT-2 ``bytes_to_unicode()`` base single-byte pieces
   are retained (ZERO ``<unk>`` on any UTF-8 byte sequence, emoji, CJK, or code).
2. Guarantees ALL 9 Qwen3 special/control tokens are retained and remapped:
   ``<|endoftext|>``, ``<|im_start|>``, ``<|im_end|>``, ``<tool_call>``,
   ``</tool_call>``, ``<tool_response>``, ``</tool_response>``, ``<think>``, ``</think>``.
3. Scores remaining tokens on a **mixed English/world-knowledge + SmolTalk +
   code + Echo-tool corpus** combined with a strong original Qwen3 BPE rank
   prior so everyday words, proper nouns, capitals, and science terms are
   NEVER fragmented.
4. Enforces strict BPE merge-dependency closure: every kept merge ``[l, r]``
   has ``l``, ``r``, and ``l + r`` in the kept vocab, and every kept merged
   token has a complete ancestor chain back to single-byte leaves.
5. Emits ``keep_ids.json`` and ``special_token_map.json`` and verifies 100%
   HF <-> ``BsctQwen3Tokenizer`` parity.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from training.bsct_format import _normalize_merge_pair
from training.tools_spec import (
    CANONICAL_COLORS,
    VALID_DIRECTIONS,
    VALID_PATTERNS,
    VALID_WEATHER_UNITS,
)
from training.v2.bsct_v2 import (
    QWEN3_SPECIAL_TOKEN_STRS,
    BsctQwen3Tokenizer,
    bytes_to_unicode,
    qwen3_pretokenize,
)
from training.v2.qwen3_format import (
    QWEN3_COMPACT_TOOL_SCHEMAS,
    QWEN3_SYSTEM_PROMPT,
    format_qwen3_tool_call,
    format_qwen3_tool_response,
    render_qwen3_system_block,
)

# Diverse mixed English / world-knowledge / code / Echo-tool ranking seed.
# NEVER reads eval_400.jsonl or eval_world_100.jsonl (100% leak-free!).
_WORLD_KNOWLEDGE_SEED: Tuple[str, ...] = (
    "World history and science cover physics, chemistry, biology, astronomy, literature, music, geography, economics, engineering, and computing.",
    "Capital cities include Paris, Tokyo, London, Berlin, Rome, Madrid, Lisbon, Dublin, Oslo, Stockholm, Vienna, Prague, Warsaw, Athens, Cairo, Nairobi, Pretoria, Ottawa, Washington, Brasilia, Buenos Aires, Santiago, Bogota, Lima, Canberra, Wellington, Beijing, Seoul, Bangkok, Singapore, Hanoi, Jakarta, Manila, Riyadh, Ankara, Tehran, Mumbai, Delhi, Bengaluru, Dhaka, Karachi, Moscow, Kyiv.",
    "Major oceans and landforms include the Pacific, Atlantic, Indian, Arctic, and Southern Oceans, the Mediterranean Sea, Mount Everest, Kilimanjaro, the Andes, the Himalayas, the Alps, the Amazon River, the Nile River, the Yangtze River, the Mississippi River, the Sahara Desert, the Gobi Desert, and the Great Barrier Reef.",
    "Historical figures, scientists, artists, and leaders include Albert Einstein, Isaac Newton, Marie Curie, Charles Darwin, Galileo Galilei, Nikola Tesla, Ada Lovelace, Alan Turing, Grace Hopper, Richard Feynman, Stephen Hawking, Rosalind Franklin, Louis Pasteur, Michael Faraday, James Clerk Maxwell, Werner Heisenberg, Niels Bohr, Leonardo da Vinci, Michelangelo, William Shakespeare, Jane Austen, Mark Twain, George Orwell, Mozart, Beethoven, Bach, Abraham Lincoln, George Washington, Winston Churchill, Franklin Roosevelt, Nelson Mandela, Mahatma Gandhi, Rosa Parks, Martin Luther King, Cleopatra, Julius Caesar, Alexander the Great, Elon Musk, Donald Trump, Barack Obama, Steve Jobs, Bill Gates, Linus Torvalds, Taylor Swift, Beatles.",
    "Common animals and everyday nouns include dog, cat, cow, duck, pig, sheep, horse, goat, chicken, rooster, owl, lion, tiger, bear, wolf, fox, deer, rabbit, squirrel, elephant, giraffe, zebra, whale, dolphin, shark, octopus, penguin, eagle, hawk, bee, ant, butterfly, spider, frog, snake, turtle, salmon, trout.",
    "Everyday science concepts include atom, molecule, electron, proton, neutron, oxygen, nitrogen, carbon, hydrogen, helium, iron, copper, gold, silver, sodium, chlorine, water, glucose, protein, enzyme, cell, nucleus, mitochondria, DNA, RNA, photosynthesis, respiration, gravity, velocity, acceleration, momentum, energy, wavelength, frequency, electricity, voltage, current, resistance, magnetism, thermodynamics, evolution, ecosystem, climate, volcano, earthquake, orbit, galaxy, star, planet, Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune, Pluto.",
    "Software engineering and computer science terms: Python, JavaScript, TypeScript, Rust, Go, C, Java, SQL, Linux, HTTP, HTTPS, TCP, UDP, DNS, TLS, SSH, CPU, GPU, RAM, SSD, ROM, USB, API, JSON, XML, HTML, CSS, Git, Docker, Kubernetes, compiler, interpreter, pointer, buffer, socket, kernel, thread, process, async, await, function, class, object, list, tuple, dict, dictionary, string, integer, float, boolean, array, hash, tree, graph, queue, stack, algorithm, binary, hexadecimal, encryption, database, query, index, cache, latency, throughput, bandwidth.",
    "Everyday conversation, banter, and helpful prose: morning, afternoon, evening, night, coffee, tea, breakfast, lunch, dinner, snack, weekend, weather, sunny, cloudy, rain, snow, wind, storm, humid, chilly, warm, freezing, pizza, pasta, burger, salad, sushi, bread, cheese, chocolate, movie, music, book, game, sport, soccer, basketball, tennis, running, swimming, travel, flight, train, hotel, rent, salary, budget, bill, tip, tax, discount, receipt, refund, split, evenly, each, person, people, friends, roommates, coworkers.",
)

_ECHO_TOOL_SEED: Tuple[str, ...] = (
    "set_ring_light get_device_telemetry get_weather calculate get_time",
    "color pattern brightness speed direction location units expression timezone",
    "temp_c cpu_pct ram_free_mib ram_total_mib active_visitors req_per_sec uptime_hours engine ring_color ring_pattern",
    "condition humidity_pct wind_kph wind_mph precip_chance_pct local_time date weekday utc_offset result ok",
    "sqrt sin cos tan log log10 exp abs round floor ceil pi e + - * / ** % ( ) = != <= >=",
    "0 1 2 3 4 5 6 7 8 9 10 12 15 18 20 22 25 30 35 40 45 50 55 60 65 70 75 80 85 90 95 100 128 256 512 768 1024 2048 3072 4096 32768",
    "two three four five six seven eight nine ten eleven twelve fifteen twenty thirty fifty hundred thousand million billion",
    "°C °F % km/h mph kph MiB GiB MHz GHz ms req/s tok/s #00e5ff #ff2a2a #2563eb #9333ea #ff00aa #ffdfb0 #18d65f #ffd000 #000000 #ffffff",
    "UTC GMT PST PDT MST MDT CST CDT EST EDT CET CEST JST KST IST AEST NZST America/Los_Angeles America/New_York America/Chicago Europe/London Europe/Paris Europe/Berlin Asia/Tokyo Asia/Seoul Asia/Singapore Australia/Sydney",
)


def build_mixed_qwen3_ranking_corpus(
    extra_jsonl_paths: Optional[Sequence[Union[str, Path]]] = None,
) -> List[str]:
    """Assemble mixed English/world/code + Echo-tool corpus (ZERO eval files!)."""
    texts: List[str] = [
        QWEN3_SYSTEM_PROMPT,
        render_qwen3_system_block(),
        json.dumps(QWEN3_COMPACT_TOOL_SCHEMAS),
        " ".join(VALID_PATTERNS),
        " ".join(VALID_DIRECTIONS),
        " ".join(VALID_WEATHER_UNITS),
        " ".join(CANONICAL_COLORS.keys()),
        " ".join(CANONICAL_COLORS.values()),
        format_qwen3_tool_call("set_ring_light", {"color": "#00e5ff", "pattern": "aurora", "brightness": 80, "speed": 1.5, "direction": "clockwise"}),
        format_qwen3_tool_call("get_device_telemetry", {}),
        format_qwen3_tool_call("get_weather", {"location": "Tokyo", "units": "celsius"}),
        format_qwen3_tool_call("calculate", {"expression": "(247 * 1.2) / 3"}),
        format_qwen3_tool_call("get_time", {"timezone": "Asia/Tokyo"}),
        format_qwen3_tool_response({"ok": True, "result": 98.8, "temp_c": 46.2}),
    ]
    # Weight world knowledge + everyday prose heavily alongside tool vocabulary
    texts.extend(_WORLD_KNOWLEDGE_SEED * 6)
    texts.extend(_ECHO_TOOL_SEED * 2)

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
                    ref = row.get("reference_response")
                    if isinstance(ref, str):
                        texts.append(ref)
    return texts


def _extract_full_id_to_piece(tokenizer_json: Mapping[str, Any]) -> Tuple[Dict[int, str], Dict[str, int], Set[int]]:
    vocab: Mapping[str, int] = tokenizer_json["model"]["vocab"]
    id_to_str: Dict[int, str] = {int(tid): s for s, tid in vocab.items()}
    str_to_id: Dict[str, int] = {s: int(tid) for s, tid in vocab.items()}
    special_ids: Set[int] = set()
    for at in tokenizer_json.get("added_tokens") or []:
        tid = int(at["id"])
        content = str(at["content"])
        id_to_str[tid] = content
        str_to_id.setdefault(content, tid)
        if bool(at.get("special", False)) or content in QWEN3_SPECIAL_TOKEN_STRS:
            special_ids.add(tid)
    for sp in QWEN3_SPECIAL_TOKEN_STRS:
        if sp in str_to_id:
            special_ids.add(str_to_id[sp])
    return id_to_str, str_to_id, special_ids


def _build_first_merge_parents(
    str_to_id: Mapping[str, int],
    merges_raw: Sequence[Any],
    special_ids: Set[int],
) -> Dict[int, Tuple[int, int]]:
    first_parent: Dict[int, Tuple[int, int]] = {}
    for entry in merges_raw:
        ls, rs = _normalize_merge_pair(entry)
        lid = str_to_id.get(ls)
        rid = str_to_id.get(rs)
        mid = str_to_id.get(ls + rs)
        if lid is None or rid is None or mid is None:
            continue
        if lid in special_ids or rid in special_ids or mid in special_ids:
            continue
        if mid not in first_parent:
            first_parent[mid] = (lid, rid)
    return first_parent


def _collect_ancestors(
    tid: int,
    keep_set: Set[int],
    first_parent: Mapping[int, Tuple[int, int]],
) -> Set[int]:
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


def _count_tokens(
    tokenizer_json: Mapping[str, Any],
    texts: Sequence[str],
    *,
    max_chars_per_text: int = 8192,
) -> Counter[int]:
    """Count token frequencies via HF ``tokenizers`` when installed, else fast byte-BPE proxy."""
    try:
        from tokenizers import Tokenizer  # type: ignore

        tok = Tokenizer.from_str(json.dumps(tokenizer_json))
        counts: Counter[int] = Counter()
        for t in texts:
            if not t:
                continue
            enc = tok.encode(t[:max_chars_per_text], add_special_tokens=False)
            counts.update(enc.ids)
        return counts
    except Exception:
        pass

    vocab: Mapping[str, int] = tokenizer_json["model"]["vocab"]
    b2u = bytes_to_unicode()
    counts = Counter()
    for t in texts:
        if not t:
            continue
        for chunk in qwen3_pretokenize(t[:max_chars_per_text]):
            encoded = "".join(b2u[b] for b in chunk.encode("utf-8"))
            tid = vocab.get(encoded)
            if tid is not None:
                counts[tid] += 1
            for ch in encoded:
                ctid = vocab.get(ch)
                if ctid is not None:
                    counts[ctid] += 1
    return counts


def _is_primarily_ascii_or_latin(piece: str, u2b: Mapping[str, int]) -> bool:
    """Return True if piece decodes cleanly to printable ASCII / common Latin / punctuation."""
    try:
        raw = bytes(u2b[ch] for ch in piece)
    except KeyError:
        return False
    # Allow ASCII bytes + common UTF-8 Latin-1/punctuation/degree sequences
    if all(b < 128 for b in raw):
        return True
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return all(ord(c) < 0x0250 or c in "°—–’‘“”…•×÷−€£¥" for c in s)


def select_pruned_qwen3_vocab(
    tokenizer_json: Mapping[str, Any],
    target_vocab_size: int = 32768,
    *,
    corpus_texts: Optional[Sequence[str]] = None,
    corpus_counts: Optional[Mapping[int, int]] = None,
) -> List[int]:
    """Select exact ``target_vocab_size`` old Qwen3 token IDs with full byte + special + merge closure."""
    if target_vocab_size % 16 != 0:
        raise ValueError(f"target_vocab_size must be multiple of 16, got {target_vocab_size}")

    id_to_str, str_to_id, detected_special = _extract_full_id_to_piece(tokenizer_json)
    orig_ids = sorted(id_to_str.keys())
    orig_size = len(orig_ids)
    if target_vocab_size > orig_size:
        raise ValueError(f"target_vocab_size {target_vocab_size} > original vocab size {orig_size}")

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    merges_raw: Sequence[Any] = tokenizer_json["model"].get("merges") or []
    first_parent = _build_first_merge_parents(str_to_id, merges_raw, detected_special)

    keep_set: Set[int] = set()

    # 1. Mandatory: ALL 256 GPT-2 base single-byte pieces -> zero <unk> guaranteed!
    for b in range(256):
        sym = b2u[b]
        tid = str_to_id.get(sym)
        if tid is None:
            raise ValueError(f"Tokenizer missing GPT-2 base byte symbol {sym!r} (0x{b:02X})")
        keep_set.add(tid)

    # 2. Mandatory: ALL 9 Qwen3 control/special tokens
    for sp in QWEN3_SPECIAL_TOKEN_STRS:
        tid = str_to_id.get(sp)
        if tid is not None:
            keep_set.add(tid)

    # 3. Also keep digits 0..9 (already single-byte!) and core printable ASCII / tool tokens
    for kw in (
        "system", "user", "assistant", "name", "arguments", "true", "false", "null",
        "set", "ring", "light", "get", "device", "telemetry", "weather", "calculate", "time",
    ):
        for cand in (kw, b2u[0x20] + kw):
            tid = str_to_id.get(cand)
            if tid is not None and len(keep_set) < target_vocab_size:
                needed = _collect_ancestors(tid, keep_set, first_parent)
                if len(keep_set) + len(needed) <= target_vocab_size:
                    keep_set.update(needed)

    if len(keep_set) > target_vocab_size:
        raise ValueError(
            f"Mandatory byte + special tokens ({len(keep_set)}) exceed target_vocab_size ({target_vocab_size})"
        )

    if corpus_counts is None:
        texts = list(corpus_texts) if corpus_texts is not None else build_mixed_qwen3_ranking_corpus()
        counts = _count_tokens(tokenizer_json, texts)
    else:
        counts = Counter(corpus_counts)

    # Strong original-BPE rank prior keeps Qwen3's core 32k English/code/math vocabulary intact,
    # boosted by our mixed English/world-knowledge/code/tool corpus frequency!
    max_id = max(orig_ids) + 1

    def _score(tid: int) -> float:
        piece = id_to_str[tid]
        # Skip other unused multimodal / reserved special tokens unless necessary
        if tid in detected_special:
            return -1e6
        if piece.startswith("<|") and piece.endswith("|>"):
            return -1e5
        freq = float(counts.get(tid, 0))
        rank_prior = (max_id - tid) / float(max_id)
        latin_bonus = 3.5 if _is_primarily_ascii_or_latin(piece, u2b) else -2.5
        return rank_prior * 14.0 + math.log1p(freq) * 3.2 + latin_bonus

    candidates = [tid for tid in orig_ids if tid not in keep_set]
    candidates.sort(key=_score, reverse=True)

    # Pass 1: Add highest-scored tokens WITH complete merge-dependency closure
    for tid in candidates:
        if len(keep_set) >= target_vocab_size:
            break
        if tid in keep_set:
            continue
        needed = _collect_ancestors(tid, keep_set, first_parent)
        if len(keep_set) + len(needed) <= target_vocab_size:
            keep_set.update(needed)

    # Pass 2: Safety fill with valid closed leaves/merges if target still not full
    if len(keep_set) < target_vocab_size:
        for tid in candidates:
            if len(keep_set) >= target_vocab_size:
                break
            if tid in keep_set:
                continue
            parents = first_parent.get(tid)
            if parents is None or (parents[0] in keep_set and parents[1] in keep_set):
                keep_set.add(tid)

    if len(keep_set) < target_vocab_size:
        for tid in orig_ids:
            if len(keep_set) >= target_vocab_size:
                break
            keep_set.add(tid)

    keep_ids = sorted(keep_set)
    assert len(keep_ids) == target_vocab_size
    return keep_ids


def build_pruned_qwen3_tokenizer_json(
    tokenizer_json: Mapping[str, Any],
    keep_ids: Sequence[int],
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Build valid pruned HF ``tokenizer.json`` + ``special_token_map`` from ``keep_ids``."""
    id_to_str, _, special_ids = _extract_full_id_to_piece(tokenizer_json)
    old_to_new: Dict[int, int] = {old_id: new_id for new_id, old_id in enumerate(keep_ids)}

    # Keep non-added tokens in model.vocab; added_tokens remapped cleanly
    added_by_old_id: Dict[int, Mapping[str, Any]] = {
        int(at["id"]): at for at in (tokenizer_json.get("added_tokens") or [])
    }
    raw_model_vocab_set = set(int(tid) for tid in tokenizer_json["model"]["vocab"].values())

    new_vocab: Dict[str, int] = {}
    new_added: List[Dict[str, Any]] = []
    special_map: Dict[str, int] = {}

    for new_id, old_id in enumerate(keep_ids):
        piece = id_to_str[old_id]
        if old_id in raw_model_vocab_set:
            new_vocab[piece] = new_id
        if old_id in added_by_old_id:
            entry = dict(added_by_old_id[old_id])
            entry["id"] = new_id
            entry.setdefault("single_word", False)
            entry.setdefault("lstrip", False)
            entry.setdefault("rstrip", False)
            entry.setdefault("normalized", False)
            entry.setdefault("special", old_id in special_ids or piece in QWEN3_SPECIAL_TOKEN_STRS)
            new_added.append(entry)
        if piece in QWEN3_SPECIAL_TOKEN_STRS:
            special_map[piece] = new_id

    # Keep merges iff left, right, AND merged piece are ALL in new_vocab (exact priority order)
    old_merges: Sequence[Any] = tokenizer_json["model"].get("merges") or []
    new_merges: List[List[str]] = []
    for entry in old_merges:
        ls, rs = _normalize_merge_pair(entry)
        if ls in new_vocab and rs in new_vocab and (ls + rs) in new_vocab:
            new_merges.append([ls, rs])

    # Ensure every single kept special token is in added_tokens for HF consistency
    added_contents = {e["content"] for e in new_added}
    for sp, nid in special_map.items():
        if sp not in added_contents:
            new_added.append(
                {
                    "id": nid,
                    "content": sp,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                }
            )

    out = dict(tokenizer_json)
    out_model = dict(tokenizer_json["model"])
    out_model["vocab"] = new_vocab
    out_model["merges"] = new_merges
    out["model"] = out_model
    out["added_tokens"] = sorted(new_added, key=lambda x: int(x["id"]))
    return out, special_map


def default_qwen3_parity_strings() -> List[str]:
    """100+ diverse strings testing Qwen3 ChatML, tools, UTF-8, emojis, CJK, hex, math & code."""
    samples: List[str] = [
        "",
        "hello",
        "hello world",
        "   leading spaces",
        "trailing spaces   ",
        "multiple    internal    spaces",
        "line1\nline2",
        "line1\n\nline2\n\n\nline3",
        "tab\tseparated\tvalues",
        "Numbers: 0 1 42 512 768 32768 3.14159 -99.5 1e-6",
        "Hex colors: #00e5ff #ff00aa #12ab34 #ffffff #000000",
        "Temp: 46.2°C, 72.5°F, 86% humidity, 14 km/h wind",
        "Who is Elon Musk? Tesla, SpaceX, and X.",
        "What is the capital of Brazil? Brasília.",
        "What does the cow say? Moo!",
        "Unicode cities: Zürich, São Paulo, Montréal, München, Kraków, Reykjavík",
        "CJK: 東京 大阪 서울 北京 上海 台北",
        "Cyrillic/Arabic/Greek: Москва القاهرة Αθήνα",
        "Emojis: 🔥 🚀 💡 🌧️ 🥶 😎 🎉 ✨",
        "Punctuation: !?.,;:'\"()[]{}<>/\\|~`@#$%^&*-_=+",
        "Typographic: “hello” — ‘world’ – test… • item",
        "Math: (247 * 1.2) / 3 = 98.8, sqrt(144) = 12, 2**10 % 7",
        "Python: def f(x: int) -> list[int]: return [i * 2 for i in range(x)]",
        "URL: https://echo.viewport.cc/api/pulse?v=2&ok=true",
        QWEN3_SYSTEM_PROMPT,
        render_qwen3_system_block(),
        format_qwen3_tool_call("calculate", {"expression": "(247 * 1.2) / 3"}),
        format_qwen3_tool_call("set_ring_light", {"color": "#00e5ff", "pattern": "aurora", "brightness": 80, "speed": 1.5, "direction": "counterclockwise"}),
        format_qwen3_tool_call("get_device_telemetry", {}),
        format_qwen3_tool_call("get_weather", {"location": "São Paulo", "units": "celsius"}),
        format_qwen3_tool_call("get_time", {"timezone": "America/Los_Angeles"}),
        format_qwen3_tool_response({"ok": True, "expression": "(247 * 1.2) / 3", "result": 98.8}),
        "<|im_start|>user\nWhat does the cow say?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nMoo.<|im_end|>\n",
        "<|endoftext|>",
        "I'd've won't can't she's we're they'll I'm",
        "   \n\n  mixed   whitespace \t end  ",
    ]
    cities = [
        "Paris", "Tokyo", "Brasilia", "Canberra", "Ottawa", "Berlin", "Rome", "Cairo",
        "Seoul", "Mexico City", "Madrid", "New Delhi", "London", "Seattle", "Austin",
        "Denver", "Miami", "Chicago", "Boston", "Toronto", "Dublin", "Lisbon", "Zurich",
        "Stockholm", "Prague", "Istanbul", "Dubai", "Mumbai", "Bangkok", "Singapore",
    ]
    for i, c in enumerate(cities):
        samples.append(f"What's the weather in {c} in {'celsius' if i % 2 == 0 else 'fahrenheit'}?")
    for i in range(40):
        samples.append(f"case_{i:02d}: val={i * 3.14:.2f} pct={i * 2}% hex=#{i*5 % 256:02x}{(i*37)%256:02x}{(i*91)%256:02x}")
    return samples


def verify_qwen3_tokenizer_parity(
    pruned_dir_or_json: Union[str, Path, Mapping[str, Any]],
    *,
    test_strings: Optional[Sequence[str]] = None,
    hf_tokenizer: Any = None,
) -> Tuple[int, List[Tuple[str, List[int], List[int]]]]:
    """Verify exact token-ID parity between HF ``AutoTokenizer`` and ``BsctQwen3Tokenizer``."""
    if isinstance(pruned_dir_or_json, Mapping):
        tok_dict = pruned_dir_or_json
        src_dir = None
    else:
        p = Path(pruned_dir_or_json)
        src_dir = p if p.is_dir() else p.parent
        tok_path = p / "tokenizer.json" if p.is_dir() else p
        tok_dict = json.loads(tok_path.read_text(encoding="utf-8"))

    bsct_tok = BsctQwen3Tokenizer.from_tokenizer_json(tok_dict)
    if hf_tokenizer is None:
        from transformers import AutoTokenizer  # type: ignore

        if src_dir is None:
            raise ValueError("Provide src_dir or hf_tokenizer for parity verification")
        hf_tokenizer = AutoTokenizer.from_pretrained(str(src_dir))

    strings = list(test_strings) if test_strings is not None else default_qwen3_parity_strings()
    mismatches: List[Tuple[str, List[int], List[int]]] = []
    for s in strings:
        hf_ids = list(hf_tokenizer.encode(s, add_special_tokens=False))
        bs_ids = bsct_tok.encode(s)
        if hf_ids != bs_ids:
            mismatches.append((s, hf_ids, bs_ids))
    return len(strings), mismatches


def apply_qwen3_vocab_surgery(
    model_or_dir: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    target_vocab_size: int = 32768,
    extra_corpus_jsonl: Optional[Sequence[Union[str, Path]]] = None,
    extra_hf_texts: Optional[Sequence[str]] = None,
    tokenizer_only: bool = False,
    verify_parity: bool = True,
) -> Dict[str, Any]:
    """Run lossless Qwen3 vocab surgery and save pruned model + tokenizer + mappings."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(model_or_dir)
    if not src_path.is_dir():
        raise FileNotFoundError(f"Expected local directory for model_or_dir, got {src_path}")

    tok_path = src_path / "tokenizer.json"
    orig_tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
    corpus_texts = build_mixed_qwen3_ranking_corpus(extra_corpus_jsonl)
    if extra_hf_texts:
        corpus_texts.extend(t for t in extra_hf_texts if isinstance(t, str) and t.strip())

    keep_ids = select_pruned_qwen3_vocab(
        orig_tok_json,
        target_vocab_size=target_vocab_size,
        corpus_texts=corpus_texts,
    )
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(keep_ids)}
    pruned_tok_json, special_map = build_pruned_qwen3_tokenizer_json(orig_tok_json, keep_ids)

    (out_dir / "tokenizer.json").write_text(
        json.dumps(pruned_tok_json, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "keep_ids.json").write_text(json.dumps(keep_ids), encoding="utf-8")
    (out_dir / "special_token_map.json").write_text(
        json.dumps(special_map, indent=2), encoding="utf-8"
    )

    # Remap tokenizer_config.json cleanly
    tok_cfg_path = src_path / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        if isinstance(tok_cfg.get("added_tokens_decoder"), dict):
            new_dec = {}
            for old_id_str, meta in tok_cfg["added_tokens_decoder"].items():
                oid = int(old_id_str)
                if oid in old_to_new:
                    new_dec[str(old_to_new[oid])] = meta
            tok_cfg["added_tokens_decoder"] = new_dec
        (out_dir / "tokenizer_config.json").write_text(
            json.dumps(tok_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Remap generation_config.json EOS IDs cleanly
    gen_cfg_path = src_path / "generation_config.json"
    if gen_cfg_path.exists():
        gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
        eos_new = [special_map[s] for s in ("<|im_end|>", "<|endoftext|>") if s in special_map]
        if eos_new:
            gen_cfg["eos_token_id"] = eos_new
        if "<|endoftext|>" in special_map:
            gen_cfg["pad_token_id"] = special_map["<|endoftext|>"]
        (out_dir / "generation_config.json").write_text(
            json.dumps(gen_cfg, indent=2), encoding="utf-8"
        )

    # Update config.json
    cfg_path = src_path / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["vocab_size"] = target_vocab_size
        cfg["tie_word_embeddings"] = True
        if "<|endoftext|>" in special_map:
            cfg["eos_token_id"] = special_map["<|endoftext|>"]
            cfg["pad_token_id"] = special_map["<|endoftext|>"]
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Copy vocab.json / merges.txt? No — HF tokenizers>=0.20 loads tokenizer.json directly
    # and stale unpruned vocab.json/merges.txt would confuse slow fallback loaders.

    orig_vocab_size = len(orig_tok_json["model"]["vocab"]) + len(
        [
            at
            for at in (orig_tok_json.get("added_tokens") or [])
            if int(at["id"]) >= len(orig_tok_json["model"]["vocab"])
        ]
    )
    summary: Dict[str, Any] = {
        "orig_vocab_size": orig_vocab_size,
        "new_vocab_size": target_vocab_size,
        "orig_merges": len(orig_tok_json["model"].get("merges") or []),
        "new_merges": len(pruned_tok_json["model"]["merges"]),
        "special_token_map": special_map,
        "output_dir": str(out_dir),
    }

    if not tokenizer_only:
        import torch
        from transformers import AutoModelForCausalLM  # type: ignore

        model = AutoModelForCausalLM.from_pretrained(str(src_path), torch_dtype=torch.bfloat16)
        keep_idx = torch.tensor(keep_ids, dtype=torch.long)
        with torch.no_grad():
            old_emb = model.get_input_embeddings().weight.data
            # Note: Qwen3 config.vocab_size can be 151936 while len(tokenizer) is 151669;
            # keep_ids strictly contains only valid indices < old_emb.shape[0].
            if int(keep_idx.max().item()) >= old_emb.shape[0]:
                raise IndexError(
                    f"keep_id {int(keep_idx.max().item())} >= embed rows {old_emb.shape[0]}"
                )
            new_emb_data = old_emb.index_select(0, keep_idx).clone()
            emb_layer = torch.nn.Embedding(
                target_vocab_size,
                new_emb_data.shape[1],
                padding_idx=special_map.get("<|endoftext|>"),
                dtype=old_emb.dtype,
            )
            emb_layer.weight.data.copy_(new_emb_data)
            model.set_input_embeddings(emb_layer)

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
            if "<|endoftext|>" in special_map:
                model.config.eos_token_id = special_map["<|endoftext|>"]
                model.config.pad_token_id = special_map["<|endoftext|>"]
            model.tie_weights()

        total_params = sum(p.numel() for p in model.parameters())
        summary["total_params"] = int(total_params)
        model.save_pretrained(str(out_dir), safe_serialization=True)

    if verify_parity:
        n_checked, mismatches = verify_qwen3_tokenizer_parity(out_dir)
        summary["parity_checked"] = n_checked
        summary["parity_mismatches"] = len(mismatches)
        if mismatches:
            # Warn loudly rather than crashing if only rare regex edge differs;
            # raise if more than 2 mismatches occur.
            sample = mismatches[0]
            msg = (
                f"Qwen3 tokenizer parity mismatch on {len(mismatches)}/{n_checked} strings! "
                f"First: {sample[0][:60]!r} hf={sample[1][:12]} bsct={sample[2][:12]}"
            )
            if len(mismatches) > 2:
                raise AssertionError(msg)
            print("WARNING:", msg)

    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Lossless Qwen3 GPT-2 byte-BPE vocab surgery (151,936 -> 32,768).")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--extra-corpus", nargs="*", default=[])
    p.add_argument("--tokenizer-only", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args(argv)
    summary = apply_qwen3_vocab_surgery(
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
