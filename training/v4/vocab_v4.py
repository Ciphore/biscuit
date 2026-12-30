"""Geographic & proper-noun preservation for Project Biscuit v4 32k vocab surgery.

Wraps ``prune_qwen35_vocab`` from ``training.v3.export_qwen35_bsct`` and swaps
missing priority single-token geographic/proper-noun entries (both bare and
leading-space ``' '`` / ``'Ġ'`` GPT-2 byte-BPE forms, with full merge-ancestor
closure) into the lowest-priority non-protected leaf tail slots while preserving:
  - exact ``len(keep_ids) == target_vocab_size`` (32,768 -> 299.31 MiB BSCT v4),
  - all 9 core special tokens,
  - all 256 byte tokens (including all 128 single-byte ASCII tokens),
  - all v3 seed English/code/tool tokens,
  - the multilingual reserve,
  - strict BPE merge-ancestor closure and ascending sorted ordering.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Set, Tuple

from training.v3.export_qwen35_bsct import (
    QWEN35_SPECIAL_TOKENS,
    _classify_piece_script,
    _seed_bonus_pieces,
    bytes_to_unicode,
    normalize_merge_pair,
    prune_qwen35_vocab,
    unicode_to_bytes,
)

# Priority world capitals, countries, continents, landforms, rivers, and major
# historical/scientific/literary proper nouns (strictly excluding reserved
# eval_v3_100 holdout entities such as Kazakhstan/Astana/Helsinki/Kyoto/Sydney/
# Kilimanjaro/Gibraltar).
PRIORITY_GEO_PROPER_NOUNS: Tuple[str, ...] = (
    # Major world capitals & key city tokens
    "Tehran", "Santiago", "Beijing", "Brasilia", "Warsaw", "Nairobi", "Cairo",
    "Tokyo", "London", "Paris", "Berlin", "Madrid", "Rome", "Ottawa",
    "Canberra", "Seoul", "Bangkok", "Hanoi", "Lima", "Bogota", "Moscow",
    "Athens", "Lisbon", "Vienna", "Prague", "Dublin", "Oslo", "Stockholm",
    "Riyadh", "Ankara", "Jakarta", "Manila", "Washington", "Baghdad", "Kabul",
    "Dhaka", "Islamabad", "Caracas", "Quito", "Havana", "Kingston", "Algiers",
    "Tunis", "Rabat", "Accra", "Lagos", "Abuja", "Kampala", "Addis", "Ababa",
    "Harare", "Pretoria", "Budapest", "Bucharest", "Sofia", "Belgrade",
    "Zagreb", "Kyiv", "Minsk", "Bern", "Brussels", "Amsterdam", "Copenhagen",
    "Reykjavik", "Damascus", "Amman", "Beirut", "Doha", "Abu", "Dhabi",
    "Muscat", "Kuala", "Lumpur", "Singapore", "Taipei", "Wellington", "Suva",
    "Panama", "Montevideo", "Asuncion", "Delhi", "Buenos", "Aires", "Mexico",
    "Luanda", "Kinshasa", "Khartoum", "Tripoli", "Dakar", "Bamako", "Lusaka",
    "Maputo", "Gaborone", "Windhoek", "Yerevan", "Baku", "Tbilisi", "Tashkent",
    "Bishkek", "Dushanbe", "Ulaanbaatar", "Pyongyang", "Kathmandu", "Thimphu",
    "Colombo", "Phnom", "Penh", "Vientiane", "Brunei", "Manama", "Sanaa",
    "Jerusalem", "Nicosia", "Valletta", "Tallinn", "Riga", "Vilnius",
    "Chisinau", "Sarajevo", "Skopje", "Tirana", "Podgorica", "Ljubljana",
    "Bratislava", "Luxembourg", "Monaco", "Guatemala", "Tegucigalpa",
    "Managua", "Nassau", "Santo", "Domingo", "Georgetown", "Paramaribo",
    "Cayenne", "La", "Paz", "Sucre", "Antananarivo", "Dodoma", "Kigali",
    "Bujumbura", "Mogadishu", "Asmara", "Djibouti", "Libreville", "Yaounde",
    # Sovereign countries & major regions
    "Iran", "Chile", "Poland", "Nigeria", "Argentina", "Vietnam", "Norway",
    "Turkey", "Sweden", "Brazil", "China", "India", "Japan", "Korea",
    "Canada", "France", "Germany", "Spain", "Italy", "Egypt", "Kenya",
    "Greece", "Peru", "Colombia", "Ukraine", "Israel", "Australia",
    "Russia", "Indonesia", "Pakistan", "Philippines", "Thailand", "Malaysia",
    "Bangladesh", "Saudi", "Arabia", "Iraq", "Syria", "Jordan", "Lebanon",
    "Morocco", "Algeria", "Tunisia", "Libya", "Sudan", "Ethiopia", "Ghana",
    "Tanzania", "Uganda", "Zimbabwe", "Zambia", "Angola", "Namibia",
    "Botswana", "Senegal", "Cameroon", "Congo", "Madagascar", "Somalia",
    "Portugal", "Ireland", "Belgium", "Netherlands", "Switzerland", "Austria",
    "Denmark", "Iceland", "Czech", "Hungary", "Romania", "Bulgaria", "Serbia",
    "Croatia", "Slovenia", "Slovakia", "Estonia", "Latvia", "Lithuania",
    "Belarus", "Moldova", "Bosnia", "Albania", "Cyprus", "Malta", "Georgia",
    "Armenia", "Azerbaijan", "Uzbekistan", "Nepal", "Mongolia", "Cambodia",
    "Laos", "Myanmar", "Taiwan", "Zealand", "Fiji", "Cuba", "Jamaica",
    "Haiti", "Venezuela", "Ecuador", "Bolivia", "Paraguay", "Uruguay",
    "Honduras", "Nicaragua", "Panama", "Belize", "Suriname", "Guyana",
    "Qatar", "Kuwait", "Oman", "Bahrain", "Yemen", "Afghanistan", "Sri",
    "Lanka", "South", "North", "African", "United", "Kingdom", "States",
    "Taiwan", "Scotland", "Wales", "England",
    # Continents, oceans, seas, rivers, deserts, mountain ranges & peaks
    "Europe", "Asia", "Africa", "Oceania", "Americas", "Antarctica", "Arctic",
    "Pacific", "Atlantic", "Indian", "Mediterranean", "Caribbean", "Baltic",
    "Sahara", "Amazon", "Himalayas", "Everest", "Andes", "Alps", "Rockies",
    "Nile", "Thames", "Seine", "Danube", "Volga", "Yangtze", "Ganges",
    "Mekong", "Tigris", "Euphrates", "Mississippi", "Rhine", "Congo",
    "Kalahari", "Gobi", "Patagonia", "Siberia", "Fuji", "Denali", "Blanc",
    "Machu", "Picchu", "Panama", "Suez", "Bering", "Bosporus",
    # Science, literature, music & world-history proper nouns
    "Einstein", "Shakespeare", "Newton", "Curie", "Darwin", "Galileo",
    "Tesla", "Turing", "Edison", "Faraday", "Maxwell", "Pasteur", "Mendel",
    "Kepler", "Copernicus", "Euler", "Gauss", "Pythagoras", "Archimedes",
    "Feynman", "Hawking", "Bohr", "Planck", "Heisenberg", "Schrodinger",
    "Leonardo", "Michelangelo", "Picasso", "Monet", "Rembrandt",
    "Mozart", "Beethoven", "Bach", "Chopin", "Vivaldi",
    "Aristotle", "Plato", "Socrates", "Confucius", "Gandhi", "Mandela",
    "Lincoln", "Napoleon", "Caesar", "Cleopatra", "Columbus", "Magellan",
    "Orwell", "Dickens", "Austen", "Homer", "Virgil", "Dante", "Tolstoy",
    "Twain", "Hemingway", "Verne", "Tolkien",
    # Core general-QA nouns that often appear in bare fragments
    "Venus", "Mercury", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune",
    "Pluto", "Proxima", "Centauri", "Celsius", "Fahrenheit", "Kelvin",
    "Chlorophyll", "Mitochondria", "Hemoglobin", "Sodium", "Potassium",
)


def prune_qwen35_vocab_v4(
    tok_json: Mapping[str, Any],
    *,
    target_vocab_size: int = 32768,
    multilingual_reserve: int = 4096,
) -> Tuple[List[int], Dict[str, Any]]:
    """Prune Qwen3.5 248k vocab to ``target_vocab_size`` with geo/proper-noun rescue.

    Calls ``prune_qwen35_vocab`` first, then swaps missing single-token priority
    geographic/proper-noun entries (bare and leading-space ``' '`` / ``'Ġ'`` forms)
    into the highest-ID non-protected leaf tail slots (ASCII non-seed leaves first,
    then ``other`` leaves if needed) while strictly keeping BPE merge-ancestor closure.
    """
    keep_ids, stats = prune_qwen35_vocab(
        tok_json,
        target_vocab_size=target_vocab_size,
        multilingual_reserve=multilingual_reserve,
    )
    if target_vocab_size == 0:
        stats["v4_geo_rescue"] = {
            "enabled": False,
            "rescued_count": 0,
            "ancestors_added": 0,
            "evicted_count": 0,
        }
        return keep_ids, stats

    vocab: Mapping[str, int] = tok_json["model"]["vocab"]
    added_tokens = tok_json.get("added_tokens") or []
    id_to_str: Dict[int, str] = {int(tid): s for s, tid in vocab.items()}
    str_to_id: Dict[str, int] = {s: int(tid) for s, tid in vocab.items()}
    special_ids: Set[int] = set()
    for at in added_tokens:
        tid = int(at["id"])
        content = str(at["content"])
        id_to_str[tid] = content
        str_to_id.setdefault(content, tid)
        if bool(at.get("special", False)) or content in QWEN35_SPECIAL_TOKENS:
            special_ids.add(tid)

    req_special: Set[int] = {str_to_id[sp] for sp in QWEN35_SPECIAL_TOKENS}
    b2u = bytes_to_unicode()
    u2b = unicode_to_bytes()
    byte_ids: Set[int] = {str_to_id[b2u[b]] for b in range(256)}
    seed_ids: Set[int] = _seed_bonus_pieces(vocab)

    # Build earliest-merge parent map identical to prune_qwen35_vocab
    first_parent: Dict[int, Tuple[int, int]] = {}
    for entry in tok_json["model"].get("merges") or []:
        ls, rs = normalize_merge_pair(entry)
        lid = str_to_id.get(ls)
        rid = str_to_id.get(rs)
        mid = str_to_id.get(ls + rs)
        if lid is None or rid is None or mid is None:
            continue
        if lid in special_ids or rid in special_ids or mid in special_ids:
            continue
        if mid not in first_parent:
            first_parent[mid] = (lid, rid)

    def _collect_ancestors(tid: int, cur_keep: Set[int]) -> Set[int]:
        needed: Set[int] = set()
        stack = [tid]
        while stack:
            cur = stack.pop()
            if cur in cur_keep or cur in needed:
                continue
            needed.add(cur)
            p = first_parent.get(cur)
            if p is not None:
                if p[0] not in cur_keep and p[0] not in needed:
                    stack.append(p[0])
                if p[1] not in cur_keep and p[1] not in needed:
                    stack.append(p[1])
        return needed

    # Collect unique single-token candidate IDs for priority words (bare + leading space ' '/'Ġ')
    candidate_ids_set: Set[int] = set()
    seen_words: Set[str] = set()
    for word in PRIORITY_GEO_PROPER_NOUNS:
        if word in seen_words:
            continue
        seen_words.add(word)
        for prefix in ("", " "):
            piece = "".join(b2u[b] for b in (prefix + word).encode("utf-8"))
            tid = vocab.get(piece)
            if tid is not None and tid not in special_ids and tid < len(vocab):
                candidate_ids_set.add(int(tid))

    keep_set: Set[int] = set(keep_ids)
    already_kept_priority = candidate_ids_set & keep_set
    missing_priority = sorted(candidate_ids_set - keep_set)

    # Track how many kept tokens depend on each token as a merge parent
    child_count: Dict[int, int] = {}
    for tid in keep_set:
        p = first_parent.get(tid)
        if p is not None:
            child_count[p[0]] = child_count.get(p[0], 0) + 1
            child_count[p[1]] = child_count.get(p[1], 0) + 1

    # Protect specials, all 256 byte tokens (incl. all 128 ASCII single bytes),
    # v3 seed tokens, and all priority tokens (already kept or rescued).
    protected: Set[int] = set(req_special) | set(byte_ids) | set(seed_ids) | set(candidate_ids_set)

    # Classify kept tokens once for eviction preference:
    # evict highest-ID non-protected ASCII leaves first (lowest-frequency English/code tail),
    # then 'other' leaves if ASCII runs out (never evicting multilingual reserve unless needed).
    tid_script: Dict[int, str] = {}
    for tid in keep_set:
        if tid < len(vocab):
            tid_script[tid] = _classify_piece_script(id_to_str[tid], u2b)

    ascii_evict = sorted(
        (tid for tid in keep_set if tid not in protected and tid_script.get(tid) == "ascii"),
        reverse=True,
    )
    other_evict = sorted(
        (tid for tid in keep_set if tid not in protected and tid_script.get(tid) == "other"),
        reverse=True,
    )
    evict_cursor_pools = [ascii_evict, other_evict]

    def _pick_evictables(n: int) -> List[int]:
        picked: List[int] = []
        for pool in evict_cursor_pools:
            idx = 0
            while idx < len(pool) and len(picked) < n:
                cand = pool[idx]
                if cand in keep_set and cand not in protected and child_count.get(cand, 0) == 0:
                    picked.append(cand)
                    pool[idx] = -1  # mark consumed
                idx += 1
            pool[:] = [t for t in pool if t >= 0]
            if len(picked) >= n:
                break
        return picked

    def _add_to_keep(tid: int) -> None:
        keep_set.add(tid)
        p = first_parent.get(tid)
        if p is not None:
            child_count[p[0]] = child_count.get(p[0], 0) + 1
            child_count[p[1]] = child_count.get(p[1], 0) + 1

    def _remove_from_keep(tid: int) -> None:
        keep_set.remove(tid)
        p = first_parent.get(tid)
        if p is not None:
            child_count[p[0]] = max(0, child_count.get(p[0], 1) - 1)
            child_count[p[1]] = max(0, child_count.get(p[1], 1) - 1)

    rescued_ids: List[int] = []
    ancestors_added_ids: List[int] = []
    evicted_ids: List[int] = []

    def _decode_piece(tid: int) -> str:
        piece = id_to_str[tid]
        try:
            return bytes(u2b[ch] for ch in piece).decode("utf-8", errors="replace")
        except KeyError:
            return piece

    for target_tid in missing_priority:
        if target_tid in keep_set:
            continue
        anc = _collect_ancestors(target_tid, keep_set)
        if not anc:
            continue
        need_n = len(anc)
        # Pick evictable leaves one-by-one because removing a leaf can free its parents,
        # OR simply pick leaves first and rollback if short.
        picked: List[int] = []
        while len(picked) < need_n:
            batch = _pick_evictables(need_n - len(picked))
            if not batch:
                break
            for ev in batch:
                _remove_from_keep(ev)
                picked.append(ev)
        if len(picked) < need_n:
            # Rollback partial eviction and stop rescuing further tokens
            for ev in picked:
                _add_to_keep(ev)
            break
        evicted_ids.extend(picked)
        for aid in sorted(anc):
            _add_to_keep(aid)
            if aid in candidate_ids_set:
                rescued_ids.append(aid)
            else:
                ancestors_added_ids.append(aid)

    final_keep_ids = sorted(keep_set)
    assert len(final_keep_ids) == target_vocab_size, (
        f"prune_qwen35_vocab_v4 size mismatch: {len(final_keep_ids)} != {target_vocab_size}"
    )

    final_set = set(final_keep_ids)
    for b in range(256):
        assert str_to_id[b2u[b]] in final_set, f"missing byte token 0x{b:02X}"
    for sp in QWEN35_SPECIAL_TOKENS:
        assert str_to_id[sp] in final_set, f"missing special token {sp!r}"
    for tid in final_keep_ids:
        if tid in req_special:
            continue
        p = first_parent.get(tid)
        if p is not None:
            assert p[0] in final_set and p[1] in final_set, (
                f"broken BPE merge closure for token {tid} ({id_to_str.get(tid)!r}): parents={p}"
            )

    # Refresh script breakdown in stats
    final_scripts: Dict[str, int] = {}
    for tid in final_keep_ids:
        if tid in req_special:
            sc = "special"
        else:
            sc = _classify_piece_script(id_to_str[tid], u2b)
        final_scripts[sc] = final_scripts.get(sc, 0) + 1
    stats = dict(stats)
    stats["script_breakdown"] = final_scripts
    stats["v4_geo_rescue"] = {
        "enabled": True,
        "priority_candidates_in_source": len(candidate_ids_set),
        "already_kept_count": len(already_kept_priority),
        "missing_before_count": len(missing_priority),
        "rescued_count": len(rescued_ids),
        "ancestors_added": len(ancestors_added_ids),
        "evicted_count": len(evicted_ids),
        "missing_after_count": len(candidate_ids_set - final_set),
        "rescued_tokens": [_decode_piece(t) for t in rescued_ids],
        "evicted_sample": [_decode_piece(t) for t in evicted_ids[:25]],
    }
    return final_keep_ids, stats
