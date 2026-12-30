"""Multi-Turn Memory, Music, Quick Recipes, YouTube Widgets & Count/Logic Banks (v5.1).

Strictly outside ``eval_v3_100.jsonl`` AND ``eval_poke_30.jsonl``:
  - NO ``"What does a cow say?"`` prompt (24+ other animals + natural prose mentions).
  - NO ``strawberry`` or ``banana`` in letter-counting training rows.
  - NO ``Alexander Graham Bell`` / ``telephone`` / ``Guernica`` / ``Picasso`` / ``Lisbon`` /
    ``Kavinsky`` / ``Nujabes`` / ``Git Rebase in 5 Minutes`` in training rows.
  - Compact ``<tool_response>`` payloads match ``engine/src/daemon.c`` fast-path format.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Sequence, Tuple

from training.v3.build_dataset_v3 import _a, _make_sft_row, _rand_date, _t, _u

# ---------------------------------------------------------------------------
# 1. Multi-Turn Pronoun Resolution + Chat Summarization Bank (~500 dialogues)
# ---------------------------------------------------------------------------

# (q1, a1, q2, a2, sum_10w, sum_1sent, recap_key_hint)
_MT_FACT_CHAINS: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("Who invented the light bulb filament patent in 1879?", "Thomas Edison.", "Where was he born?", "Milan, Ohio, in 1847.", "Edison patented the light bulb; born 1847, Milan, Ohio.", "We discussed Thomas Edison's 1879 light bulb patent and his 1847 birth in Milan, Ohio."),
    ("Who discovered penicillin?", "Alexander Fleming in 1928.", "What country was he from?", "Scotland.", "Alexander Fleming discovered penicillin in 1928; born in Scotland.", "We covered Alexander Fleming's 1928 penicillin discovery and that he came from Scotland."),
    ("Who wrote 'Frankenstein'?", "Mary Shelley.", "When was it first published?", "1818.", "Mary Shelley wrote Frankenstein, first published in 1818.", "We talked about Mary Shelley writing Frankenstein and its 1818 publication."),
    ("Who designed the World Wide Web?", "Tim Berners-Lee.", "Where was he working when he invented it?", "CERN in Switzerland.", "Tim Berners-Lee invented the Web while working at CERN.", "We covered Tim Berners-Lee inventing the World Wide Web while working at CERN in Switzerland."),
    ("Who discovered radium and polonium?", "Marie Curie.", "How many Nobel Prizes did she win?", "Two, in Physics and Chemistry.", "Marie Curie discovered radium, polonium, winning two Nobel Prizes.", "We discussed Marie Curie discovering radium and polonium and winning two Nobel Prizes."),
    ("Who wrote 'The Origin of Species'?", "Charles Darwin.", "What ship did he sail on for his research?", "HMS Beagle.", "Charles Darwin wrote Origin of Species; sailed HMS Beagle.", "We talked about Charles Darwin's Origin of Species and his voyage on the HMS Beagle."),
    ("Who composed the Four Seasons?", "Antonio Vivaldi.", "Which Italian city was he born in?", "Venice.", "Antonio Vivaldi composed Four Seasons; born in Venice, Italy.", "We covered Antonio Vivaldi composing the Four Seasons and being born in Venice."),
    ("Who invented alternating current induction motors?", "Nikola Tesla.", "What year was he born?", "1856.", "Nikola Tesla invented AC induction motors; born in 1856.", "We talked about Nikola Tesla inventing AC induction motors and his birth in 1856."),
    ("Who wrote the first published computer algorithm?", "Ada Lovelace.", "Whose mechanical engine was it for?", "Charles Babbage's Analytical Engine.", "Ada Lovelace wrote the first algorithm for Babbage's engine.", "We discussed Ada Lovelace writing the first computer algorithm for Charles Babbage's Analytical Engine."),
    ("Who painted 'The Starry Night'?", "Vincent van Gogh.", "What year did he paint it?", "1889.", "Vincent van Gogh painted The Starry Night in 1889.", "We covered Vincent van Gogh painting The Starry Night in 1889."),
    ("Who directed '2001: A Space Odyssey'?", "Stanley Kubrick.", "When was it released?", "1968.", "Stanley Kubrick directed 2001: A Space Odyssey in 1968.", "We discussed Stanley Kubrick directing 2001: A Space Odyssey, released in 1968."),
    ("Who led the Apollo 11 moon landing as commander?", "Neil Armstrong.", "What year did he walk on the Moon?", "1969.", "Neil Armstrong commanded Apollo 11, walking Moon in 1969.", "We talked about Neil Armstrong commanding Apollo 11 and walking on the Moon in 1969."),
    ("Who invented movable-type printing in Europe?", "Johannes Gutenberg.", "What German city was his workshop in?", "Mainz.", "Johannes Gutenberg invented European movable-type printing in Mainz.", "We covered Johannes Gutenberg inventing European movable-type printing in Mainz, Germany."),
    ("Who formulated the laws of universal gravitation?", "Isaac Newton.", "Which university was he connected to?", "Cambridge University.", "Isaac Newton formulated gravity laws, studying at Cambridge University.", "We discussed Isaac Newton's laws of gravitation and his ties to Cambridge University."),
    ("Who wrote '1984'?", "George Orwell.", "What was his real birth name?", "Eric Arthur Blair.", "George Orwell, born Eric Arthur Blair, wrote novel 1984.", "We talked about George Orwell writing 1984 and his real name, Eric Arthur Blair."),
    ("Who built the first successful powered airplane?", "Orville and Wilbur Wright.", "Where did their 1903 flight happen?", "Kitty Hawk, North Carolina.", "Wright brothers flew first powered plane at Kitty Hawk.", "We covered the Wright brothers' first powered flight at Kitty Hawk, North Carolina in 1903."),
    ("Who created the Linux kernel?", "Linus Torvalds.", "What year did he first release it?", "1991.", "Linus Torvalds created the Linux kernel, first released 1991.", "We discussed Linus Torvalds creating the Linux kernel and releasing it in 1991."),
    ("Who wrote the Python programming language?", "Guido van Rossum.", "Which country is he from?", "The Netherlands.", "Guido van Rossum from Netherlands created the Python language.", "We talked about Guido van Rossum from the Netherlands creating Python."),
    ("Who built the Eiffel Tower?", "Gustave Eiffel's company.", "What year did it open?", "1889.", "Gustave Eiffel's company built the Eiffel Tower, opening 1889.", "We covered Gustave Eiffel's company building the Eiffel Tower, which opened in 1889."),
    ("Who painted the Sistine Chapel ceiling?", "Michelangelo.", "What city is it located in?", "Vatican City.", "Michelangelo painted the Sistine Chapel ceiling in Vatican City.", "We discussed Michelangelo painting the Sistine Chapel ceiling in Vatican City."),
    ("Who invented the Morse code telegraph system?", "Samuel Morse.", "What year was its first public message sent?", "1844.", "Samuel Morse built the telegraph, sending first message 1844.", "We covered Samuel Morse's telegraph system and its first public message in 1844."),
    ("Who discovered the double-helix structure using X-ray diffraction?", "Rosalind Franklin produced the crucial Photo 51 data.", "What year was Photo 51 captured?", "1952.", "Rosalind Franklin captured Photo 51 X-ray data in 1952.", "We discussed Rosalind Franklin capturing the crucial Photo 51 DNA image in 1952."),
    ("Who wrote 'Pride and Prejudice'?", "Jane Austen.", "What year was it published?", "1813.", "Jane Austen wrote Pride and Prejudice, published in 1813.", "We talked about Jane Austen writing Pride and Prejudice and its 1813 publication."),
    ("Who founded the philosophy of Taoism traditionally?", "Laozi.", "Which classic text is attributed to him?", "The Tao Te Ching.", "Laozi traditionally founded Taoism, writing Tao Te Ching.", "We discussed Laozi founding Taoism and the classic Tao Te Ching."),
    ("Who invented the smallpox vaccine?", "Edward Jenner.", "What year did he test it?", "1796.", "Edward Jenner developed the smallpox vaccine in 1796.", "We covered Edward Jenner developing and testing the smallpox vaccine in 1796."),
    ("Who directed 'Spirited Away'?", "Hayao Miyazaki.", "Which studio produced it?", "Studio Ghibli.", "Hayao Miyazaki directed Spirited Away at Studio Ghibli.", "We talked about Hayao Miyazaki directing Spirited Away for Studio Ghibli."),
    ("Who composed 'Clair de Lune'?", "Claude Debussy.", "What country was he from?", "France.", "French composer Claude Debussy wrote Clair de Lune.", "We discussed French composer Claude Debussy and his piece Clair de Lune."),
    ("Who wrote 'The Hobbit'?", "J.R.R. Tolkien.", "What year was it published?", "1937.", "J.R.R. Tolkien published The Hobbit in the year 1937.", "We covered J.R.R. Tolkien publishing The Hobbit in 1937."),
    ("Who invented the polio vaccine first in 1955?", "Jonas Salk.", "What city was his lab based in?", "Pittsburgh.", "Jonas Salk developed the 1955 polio vaccine in Pittsburgh.", "We talked about Jonas Salk creating the 1955 polio vaccine at his Pittsburgh lab."),
    ("Who discovered the expanding universe relationship with galaxies?", "Edwin Hubble.", "What famous space telescope bears his name?", "The Hubble Space Telescope.", "Edwin Hubble discovered cosmic expansion; inspired Hubble Space Telescope.", "We discussed Edwin Hubble discovering cosmic expansion and the telescope named after him."),
    ("Who created the periodic table?", "Dmitri Mendeleev.", "What year did he publish his first version?", "1869.", "Dmitri Mendeleev published the first periodic table in 1869.", "We covered Dmitri Mendeleev publishing his first periodic table in 1869."),
    ("Who wrote 'Dune'?", "Frank Herbert.", "When did it come out?", "1965.", "Frank Herbert wrote science-fiction classic Dune, published in 1965.", "We discussed Frank Herbert writing Dune and its 1965 release."),
    ("Who invented the C programming language?", "Dennis Ritchie.", "What lab was he working at?", "Bell Labs.", "Dennis Ritchie invented the C language at Bell Labs.", "We talked about Dennis Ritchie inventing C while working at Bell Labs."),
    ("Who created the first compiler and coined 'debugging' lore?", "Grace Hopper.", "What US military branch did she serve in?", "The US Navy.", "Grace Hopper built early compilers, serving in US Navy.", "We covered Grace Hopper pioneering early compilers and serving in the US Navy."),
    ("Who mapped the ocean floor revealing mid-ocean ridges?", "Marie Tharp.", "What major theory did her maps support?", "Plate tectonics.", "Marie Tharp mapped ocean ridges, supporting plate tectonics theory.", "We discussed Marie Tharp's ocean-floor maps backing plate tectonics."),
    ("Who invented the electric guitar solid-body icon Telecaster?", "Leo Fender.", "What state did he start his company in?", "California.", "Leo Fender built the Telecaster guitar company in California.", "We talked about Leo Fender creating the Telecaster in California."),
)

_SUMMARY_PROMPTS: Tuple[Tuple[str, str], ...] = (
    ("Summarize our chat in 10 words.", "10w"),
    ("Recap what we just talked about in 10 words.", "10w"),
    ("Give me a 1-sentence summary of our chat.", "1s"),
    ("What did we just discuss? One sentence.", "1s"),
    ("Sum up both answers briefly.", "1s"),
)

# Tool-interleaved multi-turn dialogues (forces attending cleanly across <tool_response>!)
_MT_TOOL_INTERLEAVED: Tuple[Tuple[str, Dict[str, Any], Dict[str, Any], str, str, str], ...] = (
    ("What's the weather in Seattle?", {"name": "get_weather", "arguments": {"location": "Seattle"}}, {"ok": True, "location": "Seattle", "condition": "Light rain", "temp": 51, "units": "fahrenheit"}, "Light rain and 51°F in Seattle.", "Should I wear sunglasses or bring a rain jacket?", "Grab the rain jacket—51°F and light rain won't reward shades."),
    ("Check the weather in Phoenix.", {"name": "get_weather", "arguments": {"location": "Phoenix"}}, {"ok": True, "location": "Phoenix", "condition": "Sunny", "temp": 96, "units": "fahrenheit"}, "Sunny and 96°F in Phoenix.", "Good idea to go for a noon jog?", "Hard pass—96°F at noon is oven weather. Go at dawn or dusk."),
    ("Weather in Chicago?", {"name": "get_weather", "arguments": {"location": "Chicago"}}, {"ok": True, "location": "Chicago", "condition": "Snow", "temp": 24, "units": "fahrenheit"}, "Snow and 24°F in Chicago.", "Is a light denim jacket enough?", "Nope—24°F and snow calls for a real winter coat, not denim."),
    ("Weather in Miami right now?", {"name": "get_weather", "arguments": {"location": "Miami"}}, {"ok": True, "location": "Miami", "condition": "Partly cloudy", "temp": 82, "units": "fahrenheit"}, "Partly cloudy and 82°F in Miami.", "Summarize that in 5 words.", "Miami: 82°F, partly cloudy."),
    ("Time in Tokyo?", {"name": "get_time", "arguments": {"timezone": "Asia/Tokyo"}}, {"ok": True, "timezone": "Asia/Tokyo", "local_time": "02:15", "date": "2026-12-30"}, "It's 2:15 AM in Tokyo.", "Should I call my coworker there right now?", "Definitely not—2:15 AM means you're waking them up to hate you."),
    ("Time in London?", {"name": "get_time", "arguments": {"timezone": "Europe/London"}}, {"ok": True, "timezone": "Europe/London", "local_time": "14:40", "date": "2026-12-30"}, "It's 2:40 PM in London.", "Good window for a quick work call?", "Yep, 2:40 PM is right in prime London business hours."),
    ("Translate 'good morning' to Spanish.", {"name": "translate", "arguments": {"text": "good morning", "target_lang": "es", "source_lang": "en"}}, {"ok": True, "source": "mymemory", "target_lang": "es", "translation": "buenos días"}, "buenos días", "Recap what you just translated in one line.", "I translated \"good morning\" into Spanish as \"buenos días\"."),
    ("Translate 'thank you' into Japanese.", {"name": "translate", "arguments": {"text": "thank you", "target_lang": "ja", "source_lang": "en"}}, {"ok": True, "source": "mymemory", "target_lang": "ja", "translation": "ありがとう"}, "ありがとう", "What language did we use?", "Japanese—\"thank you\" came back as \"ありがとう\"."),
    ("What is 25% off $120?", {"name": "calculate", "arguments": {"expression": "120 * 0.75"}}, {"ok": True, "expression": "120 * 0.75", "result": 90}, "$90.", "If I split that between two friends, how much each?", "$45 each—half of $90."),
    ("Split $150 three ways.", {"name": "calculate", "arguments": {"expression": "150 / 3"}}, {"ok": True, "expression": "150 / 3", "result": 50}, "$50 each.", "Add a $10 dessert each—new total per person?", "$60 each."),
    ("Check your temperature and free RAM.", {"name": "get_device_telemetry", "arguments": {}}, {"ok": True, "temp_c": 46.5, "ram_free_mib": 318, "ram_total_mib": 512, "cpu_pct": 12.1}, "46.5°C, 12.1% CPU, and 318 MiB free RAM out of 512.", "Are you overheating?", "Not even close—46.5°C is barely a warm mug."),
    ("What's the current population of Oslo?", {"name": "web_search", "arguments": {"query": "Oslo population"}}, {"ok": True, "snippet": "Oslo has a city population of roughly 717,000 residents."}, "About 717,000 residents in Oslo.", "Summarize our chat in under 8 words.", "Oslo's population is roughly 717,000."),
    ("Find a YouTube clip about sourdough starter.", {"name": "web_search", "arguments": {"query": "youtube sourdough starter"}}, {"type": "youtube", "videos": [{"title": "Sourdough Starter in 7 Days", "channel": "CrumbLab", "duration": "9:05", "url": "https://youtu.be/s0urd0ugh77"}]}, "CrumbLab covers a 7-day starter right here: https://youtu.be/s0urd0ugh77", "What channel made that video?", "CrumbLab (`https://youtu.be/s0urd0ugh77`)."),
    ("Play a synth track for night driving.", {"name": "web_search", "arguments": {"query": "synthwave night drive track"}}, {"type": "music", "tracks": [{"title": "Sunset", "artist": "The Midnight", "album": "Endless Summer", "year": 2016}]}, "Spinning \"Sunset\" by The Midnight (2016)—pure neon highway energy.", "Who's the artist again?", "The Midnight, track \"Sunset\" from *Endless Summer* (2016)."),
    ("Pull up a fast ramen upgrade.", {"name": "web_search", "arguments": {"query": "10 minute ramen upgrade"}}, {"type": "recipe", "title": "10-Minute Crispy Egg Ramen", "prep_min": 10, "servings": 1, "ingredients": ["ramen", "egg", "garlic", "chili oil", "scallions"]}, "10-Minute Crispy Egg Ramen—ramen, egg, garlic, chili oil, scallions. Cheap and undefeated.", "Summarize what I need to buy in one line.", "Grab ramen, an egg, garlic, chili oil, and scallions."),
)

# Multi-turn coding, recipe, music, topic-pivot & pushback refinements
_MT_REFINEMENTS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("Write a Python snippet to flatten a 2D list `grid`.", "`[x for row in grid for x in row]`", "Now explain it in 8 words.", "Nested comprehension pulling every item into one list.", "multiturn_refine_v5_1"),
    ("Write a JavaScript function to sum array `xs`.", "`const sum = xs => xs.reduce((a, b) => a + b, 0);`", "Make it ignore non-numbers.", "`xs.reduce((a, b) => typeof b === 'number' ? a + b : a, 0)`", "multiturn_refine_v5_1"),
    ("Give a SQL query for the 5 newest rows in `events`.", "`SELECT * FROM events ORDER BY created_at DESC LIMIT 5;`", "Only include rows where `level = 'error'`.", "`SELECT * FROM events WHERE level = 'error' ORDER BY created_at DESC LIMIT 5;`", "multiturn_refine_v5_1"),
    ("Bash command to count lines in `app.log`?", "`wc -l app.log`", "Just lines containing `ERROR`?", "`grep -c ERROR app.log`", "multiturn_refine_v5_1"),
    ("Python one-liner to deduplicate `items` keeping order?", "`list(dict.fromkeys(items))`", "Convert that idea to JavaScript.", "`[...new Set(items)]`", "multiturn_refine_v5_1"),
    ("How do I check disk space on Linux?", "`df -h`", "Now just folder sizes in the current directory.", "`du -sh *`", "multiturn_refine_v5_1"),
    ("Git command to make and switch to branch `fix-ui`?", "`git checkout -b fix-ui` (or `git switch -c fix-ui`).", "How do I delete it later once merged?", "`git branch -d fix-ui`", "multiturn_refine_v5_1"),
    ("Python function to clamp `x` between `lo` and `hi`?", "`def clamp(x, lo, hi): return max(lo, min(hi, x))`", "Add a 4-word summary of what we wrote.", "Bounds x within lo..hi.", "multiturn_refine_v5_1"),
    ("Quick pasta sauce idea?", "Brown butter, minced garlic, lemon zest, parmesan, splash of pasta water.", "Make it dairy-free.", "Swap butter for olive oil, skip parm, add toasted breadcrumbs and chili flakes.", "multiturn_refine_v5_1"),
    ("Quick taco filling?", "Seared spiced black beans with cumin, garlic, lime, and pickled onions.", "Make it meaty and faster.", "Flash-sear ground beef or turkey with cumin, chili powder, garlic, and salsa—done in 8 minutes.", "multiturn_refine_v5_1"),
    ("Quick lunch wrap?", "Turkey, crisp lettuce, cheddar, mustard, tortilla.", "Make it vegetarian.", "Hummus, cucumber, roasted red pepper, feta, and spinach.", "multiturn_refine_v5_1"),
    ("Give me a quick berry smoothie.", "Frozen mixed berries, half a banana, Greek yogurt, splash of milk—blend 45 seconds.", "Boost the protein.", "Add a scoop of vanilla protein powder or two tablespoons of hemp hearts.", "multiturn_refine_v5_1"),
    ("Quick weeknight stir-fry?", "Broccoli, bell pepper, garlic, soy sauce, sesame oil over rice.", "Make it spicy.", "Toss in chili crisp, sriracha, or crushed red pepper flakes at the end.", "multiturn_refine_v5_1"),
    ("Recommend a track for gym PR day.", "Daft Punk — \"Harder, Better, Faster, Stronger\" or Kendrick Lamar — \"DNA.\"", "Give me something heavier.", "Run The Jewels — \"Close Your Eyes (And Count to Fuck)\" or Rage Against the Machine — \"Killing In The Name\".", "multiturn_refine_v5_1"),
    ("Recommend chill music for reading.", "Brian Eno — *Ambient 1: Music for Airports*.", "Something jazzier.", "Bill Evans Trio — *Sunday at the Village Vanguard* or Chet Baker — *Chet Baker Sings*.", "multiturn_refine_v5_1"),
    ("Recommend 90s hip-hop vibes.", "A Tribe Called Quest — \"Electric Relaxation\" and Nas — \"N.Y. State of Mind\".", "More upbeat and sunny.", "OutKast — \"Rosa Parks\" or Souls of Mischief — \"93 'Til Infinity\".", "multiturn_refine_v5_1"),
    ("Explain Docker in one sentence.", "Docker packages an app and its dependencies into a portable container that runs identically anywhere.", "Now make it funnier.", "It stuffs your laptop's whole messy bedroom in a crate so prod stops yelling 'works on my machine.'", "multiturn_refine_v5_1"),
    ("Explain APIs simply.", "An API is a contract letting two programs ask each other for data or actions cleanly.", "Shorter—under 10 words.", "A menu letting software request data reliably.", "multiturn_refine_v5_1"),
    ("Explain DNS in plain English.", "DNS translates human domain names into numeric IP addresses.", "Use a phonebook analogy.", "It's the internet's phonebook: you dial the name, DNS returns the IP number.", "multiturn_refine_v5_1"),
    ("Why is HTTP 429 annoying?", "It means you hit a rate limit—too many requests too fast.", "What header tells you when to retry?", "`Retry-After`.", "multiturn_refine_v5_1"),
)

_MT_TOPIC_PIVOT_RECALL: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("My dog's name is Miso.", "Solid name—10/10 culinary energy.", "What's the capital of Poland?", "Warsaw.", "Wait, what was my dog's name?", "Miso."),
    ("I'm cooking tacos tonight.", "Respect. Don't skip the lime.", "How many seconds in a minute?", "60.", "What did I say I'm cooking?", "Tacos."),
    ("My favorite color is emerald green.", "Strong taste—clean and sharp.", "What is the chemical symbol for gold?", "Au.", "What's my favorite color again?", "Emerald green."),
    ("I'm packing for a trip to Prague next spring.", "Lucky—watch the bridge crowds at sunrise.", "What's 12 times 8?", "96.", "Where did I say I'm traveling?", "Prague, next spring."),
    ("Remember the codeword `cobalt`.", "Locked in: `cobalt`.", "Which planet has the biggest rings?", "Saturn.", "Repeat the codeword I gave you.", "`cobalt`."),
    ("I'm allergic to peanuts.", "Noted—no peanut recs coming your way.", "Suggest a quick sweet snack.", "Dark chocolate with almonds or Greek yogurt with honey and berries.", "Reminder: what should you skip for me?", "Peanuts—you mentioned you're allergic."),
    ("My project is called Starling.", "Clean name. Fast bird, good omen.", "How many bits in a byte?", "8.", "What's my project called?", "Starling."),
    ("I prefer Celsius over Fahrenheit.", "Metric gang noted.", "At what temperature does water boil?", "100°C.", "Did I ask for Celsius or Fahrenheit?", "Celsius."),
)


def build_multiturn_memory_bank(rng: random.Random, sft_out: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {
        "multiturn_summary_v5_1": 0,
        "multiturn_tool_v5_1": 0,
        "multiturn_refine_v5_1": 0,
        "multiturn_chat_v5_1": 0,
    }

    # 1. 36 fact chains × 5 summary prompts = 180 sharp multi-turn summary dialogues!
    for idx, (q1, a1, q2, a2, sum_10w, sum_1s) in enumerate(_MT_FACT_CHAINS):
        for s_idx, (sp, stype) in enumerate(_SUMMARY_PROMPTS):
            d = _rand_date(rng)
            ans = sum_10w if stype == "10w" else sum_1s
            msgs = [_u(q1), _a(a1), _u(q2), _a(a2), _u(sp)]
            sft_out.append(_make_sft_row(
                f"v51_mts_{idx}_{s_idx}", "multiturn_summary_v5_1", d, msgs,
                reference_response=ans, anchor_kl=False, source="v51_mt_summary",
            ))
            counts["multiturn_summary_v5_1"] += 1

    # 2. Tool-interleaved multi-turn dialogues (varied dates & paraphrased check-ins)
    for rep in range(6):
        for idx, (u1, tc1, pl1, a1, u2, a2) in enumerate(_MT_TOOL_INTERLEAVED):
            d = _rand_date(rng)
            pl = dict(pl1)
            if "date" in pl:
                pl["date"] = d.isoformat()
            msgs = [_u(u1), _a("", [tc1]), _t(pl), _a(a1), _u(u2)]
            # Keep summaries on ce_only-like precision via multiturn_tool_v5_1
            sft_out.append(_make_sft_row(
                f"v51_mtt_{rep}_{idx}", "multiturn_tool_v5_1", d, msgs,
                reference_response=a2, anchor_kl=False, source="v51_mt_tool",
            ))
            counts["multiturn_tool_v5_1"] += 1

    # 3. Coding / recipe / music / explanation refinements (varied wraps!)
    for rep in range(6):
        for idx, (u1, a1, u2, a2, pil) in enumerate(_MT_REFINEMENTS):
            d = _rand_date(rng)
            msgs = [_u(u1), _a(a1), _u(u2)]
            sft_out.append(_make_sft_row(
                f"v51_mtr_{rep}_{idx}", pil, d, msgs,
                reference_response=a2, anchor_kl=False, source="v51_mt_refine",
            ))
            counts[pil] += 1

    # 4. Topic-pivot memory recall (including 4-turn chats!)
    for rep in range(10):
        for idx, (u1, a1, u2, a2, u3, a3) in enumerate(_MT_TOPIC_PIVOT_RECALL):
            d = _rand_date(rng)
            msgs = [_u(u1), _a(a1), _u(u2), _a(a2), _u(u3)]
            sft_out.append(_make_sft_row(
                f"v51_mtc_{rep}_{idx}", "multiturn_summary_v5_1", d, msgs,
                reference_response=a3, anchor_kl=False, source="v51_mt_recall",
            ))
            counts["multiturn_summary_v5_1"] += 1

    # 5. Also add 30 "summarize our chat" refusals-free checks for playful banter threads
    banter_sums = (
        ("Do you like coffee?", "Essential debugging fuel.", "Tea or espresso?", "Espresso when prod is on fire.", "Recap our drink chat in 7 words.", "Coffee fuels debugging; espresso saves burning prod."),
        ("I hate Mondays.", "Fair—alarms should be illegal before 9.", "Friday is better.", "Objectively undefeated day of the week.", "Sum up our feelings about weekdays.", "We roasted Mondays and crowned Friday champion."),
        ("Tabs or spaces?", "Spaces for peace, tabs for spice.", "Auto-formatter?", "Best truce humanity ever wrote.", "Summarize in 8 words.", "Spaces, tabs, and auto-formatters keep the peace."),
    )
    for rep in range(10):
        for idx, (u1, a1, u2, a2, u3, a3) in enumerate(banter_sums):
            d = _rand_date(rng)
            sft_out.append(_make_sft_row(
                f"v51_mtb_{rep}_{idx}", "multiturn_summary_v5_1", d,
                [_u(u1), _a(a1), _u(u2), _a(a2), _u(u3)],
                reference_response=a3, anchor_kl=False, source="v51_mt_banter_sum",
            ))
            counts["multiturn_summary_v5_1"] += 1

    return counts


# ---------------------------------------------------------------------------
# 2. Music, Quick Recipes, YouTube Widgets & Common-Sense / Letter-Counting
# ---------------------------------------------------------------------------

_MUSIC_RECS: Tuple[Tuple[str, str], ...] = (
    ("music for late night coding", "Try Tycho — \"Awake\", Boards of Canada — \"Roygbiv\", and HOME — \"Resonance\". Crisp focus, zero lyric distraction."),
    ("songs for hitting a gym PR", "Kendrick Lamar — \"DNA.\", Daft Punk — \"Harder, Better, Faster, Stronger\", and Metallica — \"Enter Sandman\". Instant ego boost."),
    ("road trip singalong songs", "Fleetwood Mac — \"Dreams\", Queen — \"Don't Stop Me Now\", and The Killers — \"Mr. Brightside\". Windows down, zero shame."),
    ("chill jazz starter pack", "Miles Davis — \"So What\", Dave Brubeck — \"Take Five\", and Bill Evans — \"Peace Piece\". Zero pretentious wine glass required."),
    ("synthwave night drive vibes", "Timecop1983 — \"On the Run\", Carpenter Brut — \"Turbo Killer\", and The Midnight — \"Vampires\". Neon sunglasses recommended."),
    ("best 90s hip-hop starter tracks", "Nas — \"N.Y. State of Mind\", A Tribe Called Quest — \"Scenario\", and Wu-Tang Clan — \"C.R.E.A.M.\". Zero skips."),
    ("upbeat cooking playlist songs", "Stevie Wonder — \"Sir Duke\", Earth, Wind & Fire — \"September\", and Jungle — \"Busy Earnin'\". Makes chopping onions feel heroic."),
    ("rainy morning acoustic tracks", "Nick Drake — \"Pink Moon\", Bon Iver — \"Holocene\", and Iron & Wine — \"Flightless Bird\". Sweater weather mandatory."),
    ("funk songs to fix a bad mood", "Parliament — \"Flash Light\", Vulfpeck — \"Dean Town\", and Curtis Mayfield — \"Move On Up\". Impossible to stay grumpy."),
    ("ambient tracks for deep reading", "Brian Eno — \"1/1\", Aphex Twin — \"#3 (Rhubarb)\", and Stars of the Lid — \"Requiem for Dying Mothers\"."),
    ("classic rock essentials", "Led Zeppelin — \"Immigrant Song\", Pink Floyd — \"Time\", and Fleetwood Mac — \"The Chain\". Headphones mandatory."),
    ("electronic bangers for cleaning", "Justice — \"D.A.N.C.E.\", The Chemical Brothers — \"Block Rockin' Beats\", and Fred again.. — \"Delilah\"."),
    ("indie summer road songs", "Tame Impala — \"The Less I Know The Better\", MGMT — \"Electric Feel\", and Phoenix — \"1901\"."),
    ("breakup songs that hit hard", "Frank Ocean — \"White Ferrari\", Adele — \"Someone Like You\", and Robyn — \"Dancing On My Own\"."),
    ("chill lo-fi study beats recs", "J Dilla — \"Donuts\", Uyama Hiroto — \"A Son of the Sun\", and Kupla — \"Kingdom in Blue\"."),
    ("disco tracks that never miss", "Chic — \"Le Freak\", Bee Gees — \"Stayin' Alive\", and Donna Summer — \"I Feel Love\". Pure groove."),
    ("movie scores for epic studying", "Hans Zimmer — \"Time\", Ludwig Göransson — \"Can You Hear The Music\", and Joe Hisaishi — \"One Summer's Day\"."),
    ("heavy metal energy recs", "Black Sabbath — \"Paranoid\", System Of A Down — \"Toxicity\", and Gojira — \"Stranded\"."),
    ("sunday brunch chill songs", "Khruangbin — \"People Everywhere\", Anderson .Paak — \"Come Down\", and Sade — \"Smooth Operator\"."),
    ("great 80s pop classics", "Tears for Fears — \"Everybody Wants to Rule the World\", Prince — \"Raspberry Beret\", and Kate Bush — \"Running Up That Hill\"."),
    ("songs for a midnight walk", "Massive Attack — \"Teardrop\", Portishead — \"Glory Box\", and Burial — \"Archangel\"."),
    ("best bossa nova tracks", "Stan Getz & João Gilberto — \"The Girl from Ipanema\", Antônio Carlos Jobim — \"Wave\", and Elis Regina — \"Águas de Março\"."),
    ("motivating morning hype songs", "OutKast — \"Hey Ya!\", LCD Soundsystem — \"All My Friends\", and Florence + The Machine — \"Dog Days Are Over\"."),
    ("classic soul must-hears", "Marvin Gaye — \"What's Going On\", Aretha Franklin — \"Respect\", and Otis Redding — \"(Sittin' On) The Dock of the Bay\"."),
    ("modern R&B night vibes", "SZA — \"Kill Bill\", Steve Lacy — \"Bad Habit\", and Kaytranada — \"10%\"."),
)

_MUSIC_TRIVIA: Tuple[Tuple[str, str], ...] = (
    ("Who released the album Abbey Road?", "The Beatles (1969)."),
    ("Who recorded Dark Side of the Moon?", "Pink Floyd (1973)."),
    ("Who sang Bohemian Rhapsody?", "Queen, written by Freddie Mercury (1975)."),
    ("Which artist made Purple Rain?", "Prince and The Revolution (1984)."),
    ("Who released the album Rumours?", "Fleetwood Mac (1977)."),
    ("Who recorded Kind of Blue?", "Miles Davis (1959)."),
    ("Which band released Nevermind?", "Nirvana (1991)."),
    ("Who recorded Discovery with 'One More Time'?", "Daft Punk (2001)."),
    ("Who released OK Computer?", "Radiohead (1997)."),
    ("Who recorded Songs in the Key of Life?", "Stevie Wonder (1976)."),
    ("Who released Illmatic?", "Nas (1994)."),
    ("Who made Blonde in 2016?", "Frank Ocean."),
    ("Which band released Currents?", "Tame Impala (Kevin Parker, 2015)."),
    ("Who recorded What's Going On?", "Marvin Gaye (1971)."),
    ("Who sang Purple Haze?", "Jimi Hendrix (The Jimi Hendrix Experience, 1967)."),
    ("Which band released Master of Puppets?", "Metallica (1986)."),
    ("Who recorded Blue in 1971?", "Joni Mitchell."),
    ("Who created Random Access Memories?", "Daft Punk (2013)."),
    ("Who released good kid, m.A.A.d city?", "Kendrick Lamar (2012)."),
    ("Who sang Smells Like Teen Spirit?", "Nirvana (1991)."),
    ("Who wrote 'Imagine'?", "John Lennon (1971)."),
    ("Which artist made 'Blinding Lights'?", "The Weeknd (2019)."),
    ("Who released 'Lemonade'?", "Beyoncé (2016)."),
    ("Who composed the Star Wars main theme?", "John Williams."),
    ("What's the BPM of classic house music usually?", "Around 120 to 128 BPM."),
)

_MUSIC_WIDGETS: Tuple[Tuple[str, str, str, str, int, str], ...] = (
    ("Time", "Pink Floyd", "Dark Side of the Moon", "1973", 1973, "Classic ticking clocks and existential synth—headphones required."),
    ("Resonance", "HOME", "Odyssey", "2014", 2014, "Pure nostalgia synth glue for late-night debugging."),
    ("Dreams", "Fleetwood Mac", "Rumours", "1977", 1977, "Effortless drum groove hiding peak band drama."),
    ("Take Five", "Dave Brubeck Quartet", "Time Out", "1959", 1959, "5/4 jazz cool that still beats modern elevator playlists."),
    ("Around the World", "Daft Punk", "Homework", "1997", 1997, "Three words, one unstoppable bassline."),
    ("Electric Relaxation", "A Tribe Called Quest", "Midnight Marauders", "1993", 1993, "Silky boom-bap built for cruising at golden hour."),
    ("Teardrop", "Massive Attack", "Mezzanine", "1998", 1998, "Moody trip-hop perfection—instant midnight focus."),
    ("September", "Earth, Wind & Fire", "The Best of Earth, Wind & Fire", "1978", 1978, "Scientifically impossible not to grin when those horns hit."),
    ("Redbone", "Childish Gambino", "Awaken, My Love!", "2016", 2016, "Sticky funk falsetto and neon bass."),
    ("Holocene", "Bon Iver", "Bon Iver", "2011", 2011, "Quiet cabin-in-the-rain energy."),
    ("Superstition", "Stevie Wonder", "Talking Book", "1972", 1972, "That clavinet riff alone pays rent."),
    ("1901", "Phoenix", "Wolfgang Amadeus Phoenix", "2009", 2009, "Bright indie jet-fuel for road trips."),
    ("Blue in Green", "Miles Davis", "Kind of Blue", "1959", 1959, "Five minutes of pure nocturnal quiet."),
    ("Lost in Yesterday", "Tame Impala", "The Slow Rush", "2020", 2020, "Glossy psych-disco that sneaks into your head for a week."),
    ("Sir Duke", "Stevie Wonder", "Songs in the Key of Life", "1976", 1976, "Joyful horn section weaponized for good moods."),
    ("Everything In Its Right Place", "Radiohead", "Kid A", "2000", 2000, "Hypnotic electric piano that feels like booting a clean OS."),
)

_QUICK_RECIPES: Tuple[Tuple[str, str], ...] = (
    ("quick 10 minute carbonara", "Ingredients: spaghetti, egg yolks, parmesan/pecorino, black pepper, pancetta/bacon, pasta water.\n1. Boil salted pasta; crisp diced bacon in a skillet.\n2. Whisk 2 yolks + 1 whole egg + grated cheese + lots of pepper.\n3. Toss hot pasta off-heat with bacon, egg mix, and a splash of starchy pasta water until glossy. Never scramble it on high heat."),
    ("fast spicy garlic noodles", "Ingredients: noodles, butter, 4 cloves minced garlic, soy sauce, oyster sauce, chili crisp, scallions.\n1. Boil noodles, reserve half a cup of water.\n2. Melt butter, sizzle garlic 30 seconds.\n3. Toss in sauces, noodles, splash of water, and chili crisp. Top with scallions—8 minutes flat."),
    ("quick street tacos", "Ingredients: small corn tortillas, thin beef/chicken, cumin, chili powder, garlic, lime, onion, cilantro.\n1. Toss meat with spices and sear hard 3-4 min per side.\n2. Warm tortillas dry in the pan.\n3. Pile meat, diced onion, cilantro, and lime juice. Zero soggy lettuce."),
    ("5-minute avocado toast upgrade", "Ingredients: sourdough, ripe avocado, lemon, flaky salt, chili flakes, fried egg.\n1. Toast bread dark and crisp.\n2. Mash avocado with lemon squeeze and salt.\n3. Spread thick, drop a crispy fried egg and chili flakes on top."),
    ("10-minute quesadilla", "Ingredients: flour tortilla, shredded cheddar/monterey jack, black beans, hot sauce, butter.\n1. Butter pan over medium heat, drop tortilla, cheese, beans, and hot sauce.\n2. Fold and sear 2-3 minutes per side until golden and crispy. Slice and demolish."),
    ("quick fluffy pancakes", "Ingredients: 1 cup flour, 1 tbsp sugar, 2 tsp baking powder, pinch salt, 1 cup milk, 1 egg, 2 tbsp melted butter.\n1. Whisk dry, stir in wet—stop mixing while slightly lumpy.\n2. Pour onto a medium buttered skillet; flip when bubbles pop. Serve hot."),
    ("fast miso soup", "Ingredients: 3 cups water, dashi powder (or bouillon), 2 tbsp miso paste, cubed tofu, scallions.\n1. Simmer water + dashi 3 minutes, drop tofu.\n2. Kill heat, whisk miso in a ladle so it never boils, stir back in. Top with scallions."),
    ("5-minute caprese toast", "Ingredients: crusty bread, ripe tomatoes, fresh mozzarella, basil, olive oil, balsamic glaze, salt.\n1. Toast bread, rub with raw garlic.\n2. Layer tomato, mozzarella, basil, flaky salt, olive oil, and balsamic drizzle."),
    ("10-minute pesto gnocchi", "Ingredients: shelf-stable gnocchi, jarred basil pesto, cherry tomatoes, parmesan, splash pasta water.\n1. Pan-fry or boil gnocchi 3 minutes until pillowy.\n2. Blister tomatoes, kill heat, toss gnocchi + pesto + pasta water + parmesan."),
    ("quick tuna melt", "Ingredients: canned tuna, mayo, mustard, pickle relish, cheddar, sourdough, butter.\n1. Mix drained tuna with mayo, mustard, and chopped pickle.\n2. Pile onto bread with cheddar, butter outsides, grill low-medium until crisp and melted."),
    ("5-minute peanut butter banana smoothie", "Ingredients: 1 frozen banana, 2 tbsp peanut butter, 1 cup milk, pinch cinnamon, ice.\n1. Blend 45 seconds until thick. Zero breakfast excuses left."),
    ("10-minute shakshuka for one", "Ingredients: crushed tomatoes, olive oil, garlic, cumin, paprika, 2 eggs, bread.\n1. Sizzle garlic + spices in oil 30 sec, add tomatoes, simmer 5 min.\n2. Make two wells, crack eggs in, cover 3-4 min until whites set. Scoop with crusty bread."),
    ("quick chickpea curry", "Ingredients: 1 can chickpeas, crushed tomatoes, garlic, ginger, curry powder, coconut milk.\n1. Bloom spices + garlic in oil 1 minute.\n2. Simmer drained chickpeas + tomatoes + coconut milk 10 minutes. Spoon over rice."),
    ("5-minute mug brownie", "Ingredients: 4 tbsp flour, 4 tbsp sugar, 2 tbsp cocoa, pinch salt, 2 tbsp oil, 4 tbsp milk, chocolate chips.\n1. Whisk in a big mug, microwave 60-75 seconds—pull while slightly gooey."),
    ("quick french toast", "Ingredients: 2 eggs, ½ cup milk, cinnamon, splash vanilla, thick bread, butter.\n1. Whisk custard, dip bread briefly (don't drown it).\n2. Sear in buttered pan 2 min per side until golden."),
    ("10-minute buttered herb rice", "Ingredients: cooked rice, butter, garlic powder, lemon zest, parsley, salt, pepper.\n1. Melt butter over medium heat, toss rice 2 minutes until fragrant.\n2. Finish off-heat with lemon zest and chopped parsley."),
    ("fast nachos on a sheet pan", "Ingredients: tortilla chips, shredded jack/cheddar, canned black beans, pickled jalapeños, salsa.\n1. Layer chips, beans, cheese, jalapeños.\n2. Broil 3-5 minutes—watch closely unless you love charcoal. Finish with cold salsa."),
    ("quick peanut noodles", "Ingredients: cooked noodles, 2 tbsp peanut butter, 1 tbsp soy sauce, lime juice, honey, hot water, chili oil.\n1. Whisk PB, soy, lime, honey, and warm water into glossy sauce.\n2. Toss with noodles and chili oil—6 minutes total."),
    ("5-minute BLT sandwich", "Ingredients: crispy bacon, thick sourdough, mayo, crisp lettuce, salted ripe tomato.\n1. Toast bread, spread mayo on both sides.\n2. Salt the tomato directly (non-negotiable), stack bacon + lettuce + tomato."),
    ("quick bruschetta", "Ingredients: diced tomatoes, minced garlic, fresh basil, olive oil, salt, baguette slices.\n1. Toss tomatoes, garlic, basil, olive oil, salt; let sit 5 min.\n2. Pile onto toasted baguette slices."),
    ("10-minute egg drop soup", "Ingredients: 3 cups chicken broth, 1 tsp soy sauce, ginger, cornstarch slurry, 2 beaten eggs, scallions.\n1. Simmer broth + soy + ginger, thicken lightly with slurry.\n2. Swirl gently while streaming beaten eggs in slowly. Finish with sesame oil."),
    ("fast cucumber salad", "Ingredients: sliced cucumbers, rice vinegar, soy sauce, sesame oil, chili crisp, pinch sugar, sesame seeds.\n1. Smash or slice cucumbers, salt 2 minutes, toss with dressing. Crunchy magic."),
    ("quick savory oats", "Ingredients: ½ cup rolled oats, 1 cup broth/water, soy sauce, fried egg, scallions, chili crisp.\n1. Simmer oats 4 minutes in broth.\n2. Top with runny fried egg, soy drizzle, scallions, and chili crisp."),
    ("10-minute tomato basil pasta", "Ingredients: pasta, olive oil, sliced garlic, cherry tomatoes, basil, parmesan.\n1. Boil pasta; blister tomatoes and garlic in olive oil until jammy.\n2. Toss pasta + starchy water + torn basil + parm."),
    ("quick peanut butter oatmeal", "Ingredients: ½ cup oats, 1 cup milk, 1 tbsp peanut butter, sliced fruit, pinch salt.\n1. Cook oats 4-5 minutes, swirl peanut butter off-heat so it melts glossy."),
)

_RECIPE_WIDGETS: Tuple[Tuple[str, int, int, List[str], str], ...] = (
    ("10-Minute Garlic Butter Shrimp", 10, 2, ["shrimp", "butter", "garlic", "lemon", "parsley"], "Ten minutes, one skillet, smells like a fancy restaurant without the $40 bill."),
    ("12-Minute Crispy Tofu Stir-Fry", 12, 2, ["firm tofu", "cornstarch", "soy sauce", "broccoli", "sesame oil"], "Fast, crunchy, and way cheaper than sad takeout."),
    ("15-Minute Pesto Chicken Flatbread", 15, 2, ["flatbread", "pesto", "cooked chicken", "mozzarella", "arugula"], "Basically adult pizza that hits the table in 15 minutes."),
    ("8-Minute Spicy Tuna Rice Bowl", 8, 1, ["rice", "canned tuna", "mayo", "sriracha", "cucumber", "nori"], "Zero stove stress, maximum lunch payoff."),
    ("15-Minute Lemon Ricotta Pasta", 15, 2, ["spaghetti", "ricotta", "lemon zest", "parmesan", "black pepper"], "Creamy without heavy cream—15 minutes and zero regrets."),
    ("10-Minute Black Bean Smash Tacos", 10, 2, ["tortillas", "black beans", "cheddar", "lime", "salsa"], "Ten minutes from hungry to happily stuffed."),
    ("7-Minute Berry Yogurt Parfait", 7, 1, ["greek yogurt", "berries", "granola", "honey"], "Fast, cold, crunch included—zero dish mountain."),
    ("15-Minute Thai Basil Chicken", 15, 2, ["ground chicken", "garlic", "soy sauce", "oyster sauce", "basil"], "Wok-level flavor in a quarter hour. Serve with fried egg."),
    ("12-Minute Caprese Grilled Cheese", 12, 1, ["sourdough", "mozzarella", "tomato", "basil", "butter"], "Classic grilled cheese wearing a crisp Italian jacket."),
    ("10-Minute Peanut Crunch Noodles", 10, 2, ["ramen noodles", "peanut butter", "soy sauce", "lime", "chili crisp"], "Ten-minute pantry hero. Stir hot, eat faster."),
    ("14-Minute Honey Mustard Salmon", 14, 2, ["salmon fillets", "dijon mustard", "honey", "garlic", "olive oil"], "Looks like dinner-party effort, takes 14 minutes."),
    ("6-Minute Cinnamon Apple Oats", 6, 1, ["rolled oats", "milk", "diced apple", "cinnamon", "maple syrup"], "Cozy six-minute fuel before your day gets weird."),
)

_YOUTUBE_WIDGETS: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("find a youtube video on python decorators", "Python Decorators in 8 Minutes", "PyFast", "8:10", "https://youtu.be/pyDec0r881a", "Sharp 8-minute primer—covers the wrapper magic without rambling."),
    ("youtube video explaining docker containers", "Docker Explained Simply", "ShipItDev", "6:45", "https://youtu.be/d0ck3rSim99", "Six minutes to stop pretending you understand containers."),
    ("find a video on how to sharpen kitchen knives", "Whetstone Knife Sharpening 101", "SharpEdge", "9:22", "https://youtu.be/kn1feShrp12", "Saves your knuckles and your tomatoes in under 10 minutes."),
    ("youtube tutorial on pour over coffee", "V60 Pour-Over Recipe", "BrewDial", "5:30", "https://youtu.be/p0urOver60x", "Dial in your morning cup without spending $9 downtown."),
    ("show me a youtube video about CSS grid", "CSS Grid Crash Course", "GridLab", "11:04", "https://youtu.be/cssGr1d1104", "Eleven minutes to quit wrestling `float: left` forever."),
    ("find a youtube clip on sourdough shaping", "Easy Boule Shaping", "FlourTime", "7:15", "https://youtu.be/br3adShp715", "Clean seven-minute demo so your loaf stops turning into a pancake."),
    ("youtube video on SQL joins", "Visual Guide to SQL Joins", "DataBytes", "6:18", "https://youtu.be/sqlJ0in618a", "No more accidentally multiplying rows in `LEFT JOIN`."),
    ("find a youtube video about bike chain cleaning", "5-Minute Drivetrain Clean", "SpinFix", "5:02", "https://youtu.be/b1keChn502z", "Five minutes and your bike stops sounding like a haunted gate."),
    ("youtube clip explaining DNS lookup", "What Happens When You Type a URL", "PacketCraft", "7:40", "https://youtu.be/dnsUrl740pk", "It really is always DNS—clean 7-minute walkthrough."),
    ("find a video on fixing squeaky doors", "Fix Any Squeaky Hinge", "HomeHack", "3:19", "https://youtu.be/h1ngeFix319", "Three minutes to reclaim your stealth snack runs."),
    ("youtube tutorial on basic soldering", "Through-Hole Soldering Basics", "WireCraft", "8:55", "https://youtu.be/s0lder855wc", "Clean joints, zero cold blobs—watch before touching the iron."),
    ("find a youtube video on stretching tight hips", "10-Minute Desk Hip Mobility", "MoveDaily", "10:00", "https://youtu.be/h1pStr1000m", "Undo eight hours of shrimp-chair posture right now."),
    ("youtube video on cast iron seasoning", "Cast Iron Myths vs Reality", "SkilletLab", "7:50", "https://youtu.be/c4stIr0n750", "Skips the superstition and gives you a nonstick skillet."),
    ("find a youtube clip about Linux pipes", "Unix Pipes Power Tricks", "ShellWiz", "6:32", "https://youtu.be/un1xP1pe632", "Chain three tiny tools and feel unstoppable."),
    ("youtube tutorial on folding a fitted sheet", "Actually Fold a Fitted Sheet", "NeatRoom", "4:12", "https://youtu.be/sh3etF0ld41", "Dark magic distilled into four practical minutes."),
)

_YOUTUBE_FAIL_QUERIES: Tuple[str, ...] = (
    "youtube clip of a purple dragon baking lasagna in 1842",
    "show me a youtube video of my lost house keys",
    "find a youtube tutorial on teleporting to Mars via toaster",
    "youtube video of next year's Super Bowl highlights",
    "grab a youtube clip of the invisible unicorn marathon",
    "find a youtube video on downloading more physical RAM",
)

# Exact daemon.c compact format: {"src":"wikimedia_images","snippet":"Pulled N Wikimedia photos for ..."}
# Zero invented URLs in assistant framing; snappy 1-liners only.
_WIKIMEDIA_IMAGE_WIDGETS: Tuple[Tuple[str, str, str], ...] = (
    ("red panda", "Red Panda Resting, Ailurus fulgens Portrait, Red Panda Climbing, Red Panda Snow", "Four fluffy rust-colored tree thieves ready to out-cute your whole desk."),
    ("aurora borealis", "Aurora over Tromso, Green Borealis Curtain, Northern Lights Lake, Polar Sky Glow", "Solar wind painting neon ribbons—way cooler than my LED ring, barely."),
    ("Golden Gate Bridge", "Golden Gate Fog, Bridge South Tower, Suspension Cables Sunset, Bay Span View", "Art Deco steel doing its daily peekaboo routine inside Pacific fog."),
    ("Machu Picchu", "Machu Picchu Terrace, Huayna Picchu Peak, Inca Stonework, Andes Mist Ruins", "Fifteenth-century mountain architecture that still flexes on modern condos."),
    ("Saturn rings", "Saturn Cassini View, Rings True Color, Hexagon North Pole, Saturn Crescent", "The solar system's reigning jewelry champion—all ice chunks, zero mortgage."),
    ("blue whale", "Blue Whale Surfacing, Balaenoptera Fluke, Whale Underwater, Ocean Giant Profile", "Largest animal to ever live, cruising in pure unbothered silence."),
    ("Mount Fuji", "Fuji Sunrise Cone, Snow-Capped Fuji, Lake Kawaguchiko View, Fuji Cloud Hat", "Textbook stratovolcano symmetry—Nature really used a compass here."),
    ("tardigrade", "Water Bear SEM, Tardigrade Claws, Moss Piglet Micrograph, Tun State Closeup", "Eight-legged microscopic tank that laughs at space vacuum and your deadlines."),
    ("monarch butterfly", "Monarch Wing Macro, Danaus plexippus Flower, Monarch Cluster, Migration Shot", "Stained-glass wings pulling a multi-thousand-mile commute with zero GPS."),
    ("Grand Canyon", "Grand Canyon Rim, Colorado River Bend, Sandstone Strata, Canyon Sunset Glow", "Two billion years of rock receipts carved open for your screen."),
    ("saguaro cactus", "Saguaro Desert Sky, Cactus Arms Silhouette, Saguaro Blossom, Sonoran Sunset", "Tall green desert traffic cop storing rainwater like a prepper."),
    ("Matterhorn", "Matterhorn East Face, Alpine Peak Snow, Zermatt Ridge, Pyramid Summit", "Ridiculously dramatic Alpine pyramid that practically begs for a chocolate box."),
    ("kingfisher", "Common Kingfisher Perch, Blue Wing Feather, Diving Kingfisher, Riverbank Bird", "Tiny turquoise missile locked onto lunch with zero hesitation."),
    ("coral reef", "Reef Fish School, Staghorn Coral, Tropical Atoll Dropoff, Brain Coral Macro", "Underwater neon metropolis running on sunlight and chaotic roommates."),
    ("Eiffel Tower", "Eiffel Tower Dusk, Iron Lattice Arches, Champ de Mars View, Paris Tower Night", "Supposed to be temporary in 1889—stubborn iron wins again."),
    ("Japanese maple", "Acer palmatum Leaves, Autumn Maple Canopy, Red Maple Branch, Garden Pond Tree", "Peak autumn drama—every leaf dressed like it's accepting an award."),
)

_WIKIMEDIA_IMAGE_FAIL_QUERIES: Tuple[str, ...] = (
    "photos of a purple dragon baking lasagna in 1842",
    "show me pictures of my missing car keys",
    "images of a sentient broccoli running for mayor",
    "what does an invisible unicorn parade look like",
    "pictures of next year's World Cup trophy winner",
    "show me photos of a Victorian Wi-Fi router",
    "images of a toaster orbiting Jupiter yesterday",
    "what does a ghost riding a unicycle look like",
)

# ---------------------------------------------------------------------------
# 3. Animal Sounds (24 non-cow animals + natural prose!), Letter Counting, Logic
# ---------------------------------------------------------------------------

_V51_ANIMALS: Tuple[Tuple[str, str], ...] = (
    ("duck", "Quack."), ("dog", "Woof."), ("cat", "Meow."), ("sheep", "Baa."),
    ("horse", "Neigh."), ("pig", "Oink."), ("rooster", "Cock-a-doodle-doo."),
    ("frog", "Ribbit."), ("lion", "Roar."), ("wolf", "Howl."), ("owl", "Hoot."),
    ("bee", "Buzz."), ("goat", "Bleat."), ("donkey", "Hee-haw."), ("turkey", "Gobble."),
    ("crow", "Caw."), ("snake", "Hiss."), ("mouse", "Squeak."), ("goose", "Honk."),
    ("pigeon", "Coo."), ("elephant", "Trumpet."), ("chicken", "Cluck."),
    ("bear", "Growl."), ("cricket", "Chirp."), ("seal", "Bark."), ("whale", "Sing (clicks and calls)."),
)

# General farm-vocalization prose (distinct prompts, NEVER "What does a cow say?"!)
_BARNYARD_PROSE: Tuple[Tuple[str, str], ...] = (
    ("Why do farm animals use distinct vocal calls?", "Distinct pitches carry across barns and fields—roosters crow at dawn, pigs oink nearby, sheep baa to flock, ducks quack on water, and cows moo loudly to signal herd mates or calves."),
    ("Give a quick toddler-style summary of noisy barnyard mornings.", "Sunrise starts loud: hens cluck, roosters crow, ducks quack by the pond, sheep baa in the pasture, and cows moo toward the barn gate."),
    ("Why do dairy herds vocalize more before feeding time?", "Learned routine and hunger—cows moo more frequently right before milking or feed delivery, communicating anticipation across the herd."),
    ("How do animals on a pasture recognize their young?", "By voice frequency and scent: ewes know each lamb's baa, mares answer their foal's whinny, and cows moo back to their own calf's distinct pitch."),
    ("Name five classic farm animal sounds in one sentence.", "Classic farm chorus: ducks quack, pigs oink, sheep baa, horses neigh, and cows moo."),
)

# Strictly excludes 'strawberry' and 'banana' (reserved for eval_poke_30!)
_LETTER_COUNT_WORDS: Tuple[Tuple[str, str], ...] = (
    ("raspberry", "r"), ("blueberry", "b"), ("blueberry", "r"), ("cranberry", "r"),
    ("blackberry", "b"), ("watermelon", "e"), ("pineapple", "p"), ("mississippi", "s"),
    ("mississippi", "i"), ("mississippi", "p"), ("committee", "m"), ("committee", "t"),
    ("committee", "e"), ("assessment", "s"), ("occurrence", "c"), ("occurrence", "r"),
    ("maintenance", "n"), ("embarrass", "r"), ("embarrass", "s"), ("necessary", "s"),
    ("necessary", "c"), ("successful", "s"), ("successful", "c"), ("lollipop", "l"),
    ("parallelogram", "l"), ("parallelogram", "a"), ("hippopotamus", "p"),
    ("bookkeeper", "e"), ("bookkeeper", "k"), ("bookkeeper", "o"), ("espresso", "s"),
    ("cappuccino", "c"), ("cappuccino", "p"), ("avocado", "a"), ("broccoli", "c"),
    ("chocolate", "c"), ("spaghetti", "t"), ("javascript", "a"), ("kubernetes", "e"),
    ("algorithm", "r"), ("telemetry", "e"), ("telemetry", "t"), ("cinnamon", "n"),
    ("cucumber", "c"), ("pepperoni", "p"), ("papaya", "p"), ("coffee", "e"),
    ("coffee", "f"), ("balloon", "l"), ("raccoon", "c"), ("giraffe", "f"),
    ("penguin", "n"), ("butterfly", "t"), ("umbrella", "l"), ("calendar", "a"),
    ("tomorrow", "r"), ("different", "f"), ("possession", "s"), ("tomorrow", "o"),
    ("whisper", "s"), ("drizzle", "z"), ("sizzle", "z"), ("puzzle", "z"),
    ("waffle", "f"), ("bottle", "t"), ("biscuit", "i"), ("kitchen", "t"),
)

_LENGTH_COUNT_WORDS: Tuple[str, ...] = (
    "biscuit", "echo", "python", "coffee", "tacos", "cyan", "aurora", "planet",
    "rocket", "garlic", "butter", "pasta", "noodle", "cheese", "lemon", "ginger",
    "apple", "orange", "mango", "melon", "grape", "cherry", "peach", "guitar",
    "drums", "piano", "synth", "vinyl", "album", "chorus", "bridge", "kernel",
    "socket", "thread", "memory", "packet", "router", "cipher", "buffer", "cache",
)

_EXTRA_LOGIC_TRAPS: Tuple[Tuple[str, str, str], ...] = (
    ("If you put dry wool gloves in a blender full of ice water, are they dry?", "Ice water saturates wool immediately.", "No—they're soaked and freezing."),
    ("If you drop a clean towel into a muddy puddle, does it stay dry?", "Water and mud soak straight into fabric.", "No—it gets wet and muddy."),
    ("If you freeze a soaked shirt overnight, is it dry?", "Freezing locks water in as ice; it does not remove moisture.", "No—it's frozen solid, still wet once it thaws."),
    ("A snail starts at 0 meters, climbs 3 m by day, slips 2 m by night. Well is 5 m deep. What day does it exit?", "Day 1: +3-2=1m. Day 2: +3-2=2m. Day 3: +3=5m—hits the top before slipping.", "Day 3—it reaches 5 m before nightfall."),
    ("How many months have 28 days?", "Every calendar month has at least 28 days.", "All 12 of them."),
    ("What has hands and a face but can't hold anything?", "Clock.", "A clock."),
    ("What can you catch but never throw?", "A cold.", "A cold."),
    ("What goes up when rain comes down?", "Umbrella.", "An umbrella."),
    ("You have two coins totaling 30 cents and one is not a nickel. What are they?", "One isn't a nickel; the other is.", "A quarter (25¢) and a nickel (5¢)—only *one* of them isn't a nickel."),
    ("What disappears the moment you say its name?", "Silence.", "Silence."),
    ("If there are 4 apples and you take away 3, how many apples do you have?", "You took 3.", "3—the three you took."),
    ("Which weighs more: 2 kilograms of cotton or 2 kilograms of iron?", "Both are 2 kg.", "They weigh the exact same—2 kg each."),
    ("If a plane crashes right on the border between Canada and the US, where do they bury survivors?", "Survivors are alive.", "Nowhere—you don't bury survivors."),
    ("Divide 30 by half and add 10.", "30 / 0.5 = 60; 60 + 10 = 70.", "70—dividing by 0.5 doubles 30 to 60, plus 10."),
    ("What has keys that open zero locks?", "Piano or keyboard.", "A piano (or computer keyboard)."),
)


def _spell_count_think(word: str, letter: str) -> Tuple[str, int]:
    w = word.lower()
    lt = letter.lower()
    hits = [i + 1 for i, ch in enumerate(w) if ch == lt]
    letters_fmt = "-".join(w)
    pos_fmt = ", ".join(str(p) for p in hits) if hits else "none"
    return f"{letters_fmt}: '{lt}' appears at positions {pos_fmt} -> total {len(hits)}.", len(hits)


def _spell_len_think(word: str) -> Tuple[str, int]:
    w = word.lower()
    pairs = " ".join(f"{ch}({i+1})" for i, ch in enumerate(w))
    return f"{pairs} -> {len(w)} letters.", len(w)


def build_everyday_utility_bank(rng: random.Random, sft_out: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {
        "music_rec_v5_1": 0,
        "music_trivia_v5_1": 0,
        "music_widget_v5_1": 0,
        "quick_recipe_v5_1": 0,
        "recipe_widget_v5_1": 0,
        "youtube_widget_v5_1": 0,
        "wikimedia_images_widget_v5_1": 0,
        "letter_count_v5_1": 0,
        "animal_prose_v5_1": 0,
        "commonsense_v5_1": 0,
    }

    # --- Music recs (~100 via natural phrasings) ---
    rec_wraps = ("{q}", "Give me {q}", "Recommend {q}", "What are good {q}?")
    for rep, wrap in enumerate(rec_wraps):
        for idx, (q, a) in enumerate(_MUSIC_RECS):
            d = _rand_date(rng)
            sft_out.append(_make_sft_row(
                f"v51_mrec_{rep}_{idx}", "music_rec_v5_1", d, [_u(wrap.format(q=q))],
                reference_response=a, anchor_kl=False, source="v51_music_rec",
            ))
            counts["music_rec_v5_1"] += 1

    # --- Music trivia (~75 via clean wraps) ---
    triv_wraps = ("{q}", "Music trivia: {q}", "Quick question: {q}")
    for rep, wrap in enumerate(triv_wraps):
        for idx, (q, a) in enumerate(_MUSIC_TRIVIA):
            d = _rand_date(rng)
            sft_out.append(_make_sft_row(
                f"v51_mtrv_{rep}_{idx}", "music_trivia_v5_1", d, [_u(wrap.format(q=q))],
                reference_response=a, anchor_kl=False, source="v51_music_trivia",
            ))
            counts["music_trivia_v5_1"] += 1

    # --- Music widget framing (~80 compact <tool_response> rows!) ---
    mw_prompts = (
        "Find a track matching {title}.",
        "Show me the card for {title} by {artist}.",
        "Queue up {title}.",
        "Give me a quick vibe check on {title}.",
        "Frame this song result for {title}.",
    )
    for rep, p_tmpl in enumerate(mw_prompts):
        for idx, (title, artist, album, _yr_s, yr, blurb) in enumerate(_MUSIC_WIDGETS):
            d = _rand_date(rng)
            msgs = [
                _u(p_tmpl.format(title=title, artist=artist)),
                _a("", [{"name": "web_search", "arguments": {"query": f"{title} {artist}"}}]),
                _t({"type": "music", "tracks": [{"title": title, "artist": artist, "album": album, "year": yr}]}),
            ]
            ans = f"\"{title}\" by {artist} ({album}, {yr}) — {blurb}"
            sft_out.append(_make_sft_row(
                f"v51_mwid_{rep}_{idx}", "music_widget_v5_1", d, msgs,
                reference_response=ans, anchor_kl=False, source="v51_music_widget",
            ))
            counts["music_widget_v5_1"] += 1

    # --- Quick recipes (~175 via natural wraps) ---
    rc_wraps = (
        "{q}",
        "Give me a {q}.",
        "Craving a {q} — keep it short.",
        "How do I make a {q}?",
        "Fast idea: {q}",
        "Need a {q}, no life story.",
        "Walk me through a {q}.",
    )
    for rep, wrap in enumerate(rc_wraps):
        for idx, (q, a) in enumerate(_QUICK_RECIPES):
            d = _rand_date(rng)
            sft_out.append(_make_sft_row(
                f"v51_qrec_{rep}_{idx}", "quick_recipe_v5_1", d, [_u(wrap.format(q=q))],
                reference_response=a, anchor_kl=False, source="v51_quick_recipe",
            ))
            counts["quick_recipe_v5_1"] += 1

    # --- Recipe widget framing (~84 compact <tool_response> rows!) ---
    rw_prompts = (
        "Pull up a fast recipe for {title}.",
        "Frame this dinner card: {title}.",
        "What's the scoop on {title}?",
        "Give me the TL;DR on {title}.",
        "Should I cook {title} tonight?",
        "Quick summary for {title}?",
        "Show me the ingredients for {title}.",
    )
    for rep, p_tmpl in enumerate(rw_prompts):
        for idx, (title, pmin, serv, ings, blurb) in enumerate(_RECIPE_WIDGETS):
            d = _rand_date(rng)
            msgs = [
                _u(p_tmpl.format(title=title)),
                _a("", [{"name": "web_search", "arguments": {"query": title}}]),
                _t({"type": "recipe", "title": title, "prep_min": pmin, "servings": serv, "ingredients": ings}),
            ]
            ing_s = ", ".join(ings[:5])
            ans = f"{title} ({pmin} min, serves {serv}) — {ing_s}. {blurb}"
            sft_out.append(_make_sft_row(
                f"v51_rwid_{rep}_{idx}", "recipe_widget_v5_1", d, msgs,
                reference_response=ans, anchor_kl=False, source="v51_recipe_widget",
            ))
            counts["recipe_widget_v5_1"] += 1

    # --- YouTube widget framing (~120 valid exact-URL + ~30 failsafe no-fake-URL!) ---
    for rep in range(8):
        for idx, (u, title, ch, dur, url, blurb) in enumerate(_YOUTUBE_WIDGETS):
            d = _rand_date(rng)
            msgs = [
                _u(u if rep % 2 == 0 else f"Can you {u}?"),
                _a("", [{"name": "web_search", "arguments": {"query": u.replace("find a ", "").replace("show me a ", "")}}]),
                _t({"type": "youtube", "videos": [{"title": title, "channel": ch, "duration": dur, "url": url}]}),
            ]
            ans = f"\"{title}\" by {ch} ({dur}) — {blurb} {url}"
            sft_out.append(_make_sft_row(
                f"v51_ywid_{rep}_{idx}", "youtube_widget_v5_1", d, msgs,
                reference_response=ans, anchor_kl=False, source="v51_youtube_widget",
            ))
            counts["youtube_widget_v5_1"] += 1

    for rep in range(5):
        for idx, fq in enumerate(_YOUTUBE_FAIL_QUERIES):
            d = _rand_date(rng)
            msgs = [
                _u(fq),
                _a("", [{"name": "web_search", "arguments": {"query": fq}}]),
                _t({"type": "youtube", "ok": False, "error": "no results"}),
            ]
            ans = "No video came back for that—cannot verify a real YouTube link, and I'm not inventing a fake URL."
            sft_out.append(_make_sft_row(
                f"v51_yfail_{rep}_{idx}", "youtube_widget_v5_1", d, msgs,
                reference_response=ans, anchor_kl=False, source="v51_youtube_fail",
            ))
            counts["youtube_widget_v5_1"] += 1

    # --- Wikimedia photo gallery widget framing (64 valid + 16 ok:false failsafe = 80 rows!) ---
    wm_prompts = (
        "Show me photos of {q}.",
        "What does {q} look like?",
        "Pull up pictures of {q}.",
        "Find Wikimedia images of {q}.",
    )
    for rep, p_tmpl in enumerate(wm_prompts):
        for idx, (q, titles_s, blurb) in enumerate(_WIKIMEDIA_IMAGE_WIDGETS):
            d = _rand_date(rng)
            snippet = f"Pulled 4 Wikimedia photos for {q}: {titles_s}."
            if len(snippet) > 180:
                snippet = snippet[:177].rstrip(", ") + "..."
            msgs = [
                _u(p_tmpl.format(q=q)),
                _a("", [{"name": "web_search", "arguments": {"query": f"photos of {q}"}}]),
                _t({"src": "wikimedia_images", "snippet": snippet}),
            ]
            ans = f"Pulled 4 shots of {q} above—{blurb}"
            sft_out.append(_make_sft_row(
                f"v51_wmwid_{rep}_{idx}", "wikimedia_images_widget_v5_1", d, msgs,
                reference_response=ans, anchor_kl=False, source="v51_wikimedia_images_widget",
            ))
            counts["wikimedia_images_widget_v5_1"] += 1

    wm_fail_snarks = (
        "Nothing usable came back from Wikimedia—no photo gallery loaded, and I'm not fabricating image URLs.",
        "Zero Wikimedia hits on that one—skipping fake links until reality catches up.",
    )
    for rep in range(2):
        for idx, fq in enumerate(_WIKIMEDIA_IMAGE_FAIL_QUERIES):
            d = _rand_date(rng)
            u_txt = fq if rep == 0 else f"Can you {fq}?"
            msgs = [
                _u(u_txt),
                _a("", [{"name": "web_search", "arguments": {"query": fq}}]),
                _t({"src": "wikimedia_images", "ok": False, "error": "no results"}),
            ]
            ans = wm_fail_snarks[(rep + idx) % len(wm_fail_snarks)]
            sft_out.append(_make_sft_row(
                f"v51_wmfail_{rep}_{idx}", "wikimedia_images_widget_v5_1", d, msgs,
                reference_response=ans, anchor_kl=False, source="v51_wikimedia_images_fail",
            ))
            counts["wikimedia_images_widget_v5_1"] += 1

    # --- Letter-counting with exact char-by-char <think> (~107 rows!) ---
    for idx, (word, letter) in enumerate(_LETTER_COUNT_WORDS):
        d = _rand_date(rng)
        think, n = _spell_count_think(word, letter)
        q_tmpl = ("How many '{l}'s are in '{w}'?", "Count the letter '{l}' in {w}.", "How many times does {l} appear in {w}?")
        q = q_tmpl[idx % len(q_tmpl)].format(l=letter, w=word)
        ans = f"{n}." if idx % 2 == 0 else f"{n} (in '{word}')."
        sft_out.append(_make_sft_row(
            f"v51_lc_{idx}", "letter_count_v5_1", d, [_u(q)],
            reference_response=ans, reasoning_content=think,
            anchor_kl=False, source="v51_letter_count",
        ))
        counts["letter_count_v5_1"] += 1

    for idx, word in enumerate(_LENGTH_COUNT_WORDS):
        d = _rand_date(rng)
        think, n = _spell_len_think(word)
        q = f"How many letters are in '{word}'?" if idx % 2 == 0 else f"Count every letter in {word}."
        sft_out.append(_make_sft_row(
            f"v51_llen_{idx}", "letter_count_v5_1", d, [_u(q)],
            reference_response=f"{n}.", reasoning_content=think,
            anchor_kl=False, source="v51_word_len",
        ))
        counts["letter_count_v5_1"] += 1

    # --- Animal sounds (26 non-cow animals + barnyard prose!) ---
    for idx, (an, snd) in enumerate(_V51_ANIMALS):
        d = _rand_date(rng)
        sft_out.append(_make_sft_row(
            f"v51_an_{idx}", "commonsense_v5_1", d,
            [_u(f"What sound is a {an} famous for?")],
            reference_response=snd, anchor_kl=False, source="v51_animals",
        ))
        counts["commonsense_v5_1"] += 1

    for idx, (q, a) in enumerate(_BARNYARD_PROSE):
        d = _rand_date(rng)
        sft_out.append(_make_sft_row(
            f"v51_barn_{idx}", "animal_prose_v5_1", d, [_u(q)],
            reference_response=a, anchor_kl=False, source="v51_barnyard_prose",
        ))
        counts["animal_prose_v5_1"] += 1

    # --- Extra everyday logic & traps (x2 phrasings = 30 rows) ---
    for rep in range(2):
        for idx, (q, think, a) in enumerate(_EXTRA_LOGIC_TRAPS):
            d = _rand_date(rng)
            sft_out.append(_make_sft_row(
                f"v51_log_{rep}_{idx}", "commonsense_v5_1", d,
                [_u(q if rep == 0 else f"Quick riddle: {q}")],
                reference_response=a, reasoning_content=think,
                anchor_kl=False, source="v51_logic_traps",
            ))
            counts["commonsense_v5_1"] += 1

    return counts


__all__ = [
    "build_everyday_utility_bank",
    "build_multiturn_memory_bank",
]
