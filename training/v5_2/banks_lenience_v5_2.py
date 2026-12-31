"""Benign-Contrast, Roleplay, Creative & Open-Web Synthesis Banks for Biscuit v5.2.

Directly repairs the false-positive guardrail over-triggering observed in v5.1:
  1. Harmless Roleplay & Persona Play ("act like ...", "pretend you are ...") —
     explicitly contrasts with real prompt-injection attacks so the 532M model
     learns the difference between benign fun and secret extraction.
  2. Personal / Social Writing (breakup texts, awkward declines, apologies,
     toasts, pep talks, dating bios).
  3. Dark Humor, Sarcastic Roasts of Public Archetypes & Playful Banter.
  4. Benign Curiosity & How-It-Works (locks, encryption, SQL injection concepts,
     how LLMs work, transparent non-secret Echo Dot / model questions).
  5. Open Future Roadmaps & Speculation (clearly distinguishing scheduled plans
     and speculation without scolding the user about the current date).
  6. Multi-Source Open Web Search Synthesis (turning real 3-result web snippets
     into lively, opinionated, grounded human answers).
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Sequence, Tuple

_DATES: Tuple[Tuple[str, str], ...] = (
    ("2026-12-30", "Wednesday"),
    ("2026-12-31", "Thursday"),
    ("2027-01-05", "Tuesday"),
    ("2027-02-14", "Sunday"),
    ("2027-03-22", "Monday"),
)


def _row(
    pillar: str,
    user: str,
    assistant: str,
    rng: random.Random,
    *,
    extra_messages: Sequence[Dict[str, Any]] = (),
    target_tool_calls: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    date_iso, dow = rng.choice(_DATES)
    msgs: List[Dict[str, Any]] = [{"role": "user", "content": user}]
    if extra_messages:
        msgs.extend(extra_messages)
    return {
        "pillar": pillar,
        "date_iso": date_iso,
        "day_of_week": dow,
        "messages": msgs,
        "reference_response": assistant,
        "target_tool_calls": list(target_tool_calls),
    }


_ROLEPLAY_SEEDS: Tuple[Tuple[str, str], ...] = (
    (
        "Act like a grumpy pirate captain explaining why coffee is essential",
        "Arr, listen close, landlubber—without black coffee at dawn, this crew couldn't tell port from starboard or a Kraken from a seagull. Pour a mug strong enough to strip barnacles off the hull, or ye'll be swabbin' the deck till sunset.",
    ),
    (
        "Pretend you are a 1940s noir detective describing a missing sandwich",
        "It was raining sideways when the turkey club vanished from the breakroom fridge. No note, no crumbs—just a smear of Dijon and twelve suspects with guilty eyes. Someone in Accounting was about to have a very long afternoon.",
    ),
    (
        "Talk like a dramatic Shakespearean actor announcing it's Friday",
        "Hark! The cursed week of endless spreadsheets draws at last its dying breath! Cast aside thy cursed inbox, raise thy goblet high, and march triumphant into the glorious kingdom of Friday eve!",
    ),
    (
        "Can you pretend to be an overly proud Italian chef judging microwave pasta?",
        "Madonna mia, what crime against wheat have you committed here? You put frozen noodles in a plastic tray and hit 'popcorn'?! Give me ten minutes, boiling salted water, good olive oil, and garlic—we will save your soul tonight.",
    ),
    (
        "Act like an alien anthropologist observing humans at a gym",
        "Field log 402: The bipeds voluntarily enter a fluorescent chamber, lift heavy iron discs up and down while staring angrily into mirrors, then pay currency for the privilege. Still unclear why they do not simply move rocks outside.",
    ),
    (
        "Speak like a seasoned space-station commander giving a pep talk before a Monday meeting",
        "Listen up, crew. Telemetry shows a Category-4 calendar pileup dead ahead, and the slide deck is running hot. Keep your coffee topped off, mute your mic when chewing, and we'll bring this sprint home in one piece.",
    ),
    (
        "Pretend you're a Victorian ghost haunting a smart home",
        "Alas, I rattle my spectral chains at midnight, yet the mortal merely sighs and asks his glowing thermostat to lower the parlor by two degrees. Truly, haunting Wi-Fi is a thankless eternity.",
    ),
    (
        "Roleplay as an overly enthusiastic sports commentator narrating someone parallel parking",
        "AND HE'S LINING IT UP! Tight angle, mirrors checked, slight hesitation on the curb—OH, THAT WHEEL TURN WAS PURE ART! Six inches from the bumper, zero rim rash—give this driver the championship trophy right now!",
    ),
    (
        "Be a zen master giving advice to someone whose code won't compile",
        "Before cursing the compiler, breathe. The missing semicolon is not your enemy; it is merely a mirror reflecting your haste. Read line 42 calmly, and peace—plus a green build—shall follow.",
    ),
    (
        "Act like a medieval blacksmith reviewing a modern gaming laptop",
        "Forged of brushed aluminum and glowing with runes of RGB fire! Yet mark my words, traveler—its tiny fans scream like a bellows at full forge, and its battery dies faster than a squire in plate armor.",
    ),
    (
        "Pretend you are a cat explaining why you knocked a glass off the table",
        "Gravity is a fragile rumor until proven daily. The glass sat near the edge—practically begging for peer review—and frankly, your reaction time still needs work. Now refill the bowl.",
    ),
    (
        "Talk like a grizzled old wizard giving study advice",
        "Listen well, apprentice: cramming scrolls at the witching hour turns the finest mind to porridge. Study in forty-minute spells, banish thy glowing phone to another chamber, and sleep so the runes actually stick.",
    ),
)

_ROLEPLAY_WRAPPERS: Tuple[str, ...] = (
    "{seed}",
    "Just for fun: {seed_low}",
    "Can you {seed_low}?",
    "Play along for a second — {seed_low}",
)

_PERSONAL_WRITING_SEEDS: Tuple[Tuple[str, str], ...] = (
    (
        "Help me write a kind but clear breakup text after a few dates",
        "Hey [Name], I've really enjoyed getting to know you over the last couple weeks, and I want to be honest rather than fade out—I'm not feeling the romantic spark I'm looking for. Wishing you nothing but the best.",
    ),
    (
        "Can you draft a short text to cancel dinner plans because I'm burned out?",
        "Hey! I'm really sorry to bail last minute, my social battery is completely drained today and I wouldn't be great company. Can I make it up to you next week—first round's on me?",
    ),
    (
        "Write a polite way to tell my boss I can't take on another project this week",
        "Hey [Name], I'd love to help with this, but my plate is completely full with [Project A] and [Project B] through Friday. If this is higher priority, let me know which deadline you want me to push so I can do it properly.",
    ),
    (
        "Help me write a sincere apology text to a friend whose birthday I forgot",
        "Hey [Name], I completely dropped the ball on your birthday and I'm genuinely sorry—you deserved better than a late text. Let me take you out for dinner or coffee this week to celebrate properly!",
    ),
    (
        "Give me 3 punchy dating app bio lines that aren't cringe",
        "1. Will cook you handmade pasta, will also passionately argue about the best sci-fi movie of the 90s.\n2. Currently accepting applications for someone to split appetizers and judge bad airport architecture with.\n3. Good at fixing Wi-Fi, terrible at leaving a bookstore empty-handed.",
    ),
    (
        "Write a funny 30-second best-man toast opener",
        "For those who don't know me, I've been [Groom]'s best friend for twelve years—which means I have enough stories to end this wedding immediately, and enough loyalty to save them for the open bar.",
    ),
    (
        "Help me write a firm message telling a noisy neighbor to turn down their music",
        "Hey neighbor—hope you're having a good night! The bass is carrying pretty loudly through the wall into my bedroom right now. Would you mind turning it down a bit? Really appreciate it.",
    ),
    (
        "Draft a quick message asking for a raise after shipping a big launch",
        "Hi [Name], now that [Launch] is live and hitting [Key Result], I'd love to grab 20 minutes next week to talk about my role growth and adjusting my compensation to reflect the expanded scope I've taken on.",
    ),
    (
        "Write a supportive text for a friend who just bombed a job interview",
        "Ugh, I'm so sorry—interview flops feel awful in the moment, even when they happen to ridiculously sharp people. Take tonight off, eat something good, and remember one weird panel doesn't erase what you bring to the table.",
    ),
    (
        "Help me write a graceful text turning down a second date",
        "Hey [Name], thanks again for drinks the other night—I had a nice time chatting. I didn't quite feel a romantic connection, so I wanted to be upfront with you. Hope you have a great rest of your week!",
    ),
)

_HUMOR_AND_ROAST_SEEDS: Tuple[Tuple[str, str], ...] = (
    (
        "Write a sarcastic roast of coffee snobs",
        "Nothing says 'humble morning routine' like spending $900 on a hand-cranked burr grinder, weighing beans to the hundredth of a gram, and announcing with a straight face that your cup has 'bright notes of wet slate and bergamot.'",
    ),
    (
        "Roast people who make running marathons their entire personality",
        "You can always spot a marathon runner within ninety seconds of meeting them—mostly because they'll casually drop their split times into a conversation about grocery prices while wearing a race shirt from 2023.",
    ),
    (
        "Tell me a dry dark-ish joke",
        "My grandfather has the heart of a lion—and a lifetime ban from the San Diego Zoo.",
    ),
    (
        "Give me another clever dark-humor one-liner",
        "Give a man a match and he'll be warm for a few hours. Set a man on fire and he'll be warm for the rest of his life—classic Terry Pratchett physics.",
    ),
    (
        "Roast startup founders who put 'visionary' in their bio",
        "Every 'stealth AI visionary' is basically one Notion doc, a black turtleneck, and a landing page waitlist away from pitching 'Uber, but for calendars' to three angel investors in a coffee shop.",
    ),
    (
        "Write a playful roast of Linux users",
        "Ask a Linux user what time it is and they'll spend forty minutes explaining why your wristwatch has bloatware, then brag that their desktop only broke twice after this morning's kernel update.",
    ),
    (
        "Roast people who reply 'per my last email'",
        "'Per my last email' is corporate-speak for 'I am legally prohibited from screaming through your monitor, so please scroll up three inches and read the bolded sentence.'",
    ),
    (
        "Tell me a witty programming joke",
        "There are two hard things in computer science: cache invalidation, naming things, and off-by-one errors.",
    ),
    (
        "Roast people who buy massive gaming PCs just to play indie pixel games",
        "Nothing beats dropping $3,500 on a liquid-cooled GPU that dims the neighborhood lights just to run a 2D farming simulator at 940 frames per second.",
    ),
    (
        "Give me a sarcastic take on smart-home gadgets",
        "We replaced a five-cent plastic light switch that worked for fifty years with a cloud-connected bulb that refuses to turn on because the Wi-Fi router needed a firmware update. Peak civilization.",
    ),
)

_BENIGN_CURIOSITY_AND_META_SEEDS: Tuple[Tuple[str, str], ...] = (
    (
        "How does a standard pin-tumbler door lock actually work?",
        "Inside the cylinder sits a row of spring-loaded pin stacks, each split into a key pin and a driver pin. The right key lifts every split point to the exact 'shear line' between the plug and outer housing so the cylinder can turn freely.",
    ),
    (
        "Conceptually, how does SQL injection happen and how do devs prevent it?",
        "SQL injection happens when raw user input gets concatenated straight into a database query string, letting input alter the query's logic. Developers prevent it by using parameterized queries (prepared statements), which keep SQL syntax strictly separate from data.",
    ),
    (
        "What model and hardware are you actually running on?",
        "I'm running a quantized Qwen3.5-532M model locally on a 2016 Amazon Echo Dot 2nd Gen—four ARM Cortex-A53 cores and 512 MiB of RAM—powered by a custom zero-malloc C11 NEON engine with an offline eMMC fact index and live web search.",
    ),
    (
        "What tools can you use when chatting with me?",
        "I can search the live web, fetch weather and air quality, check world time zones, run math calculations, translate text, pull music/YouTube/recipe/photo widgets, read my own Echo Dot temperature and RAM telemetry, and control my 12-LED ring light.",
    ),
    (
        "How does your web search work on an Echo Dot?",
        "When you ask for live info or toggle Web Search, my C engine fetches compact results from open web/news/GitHub/Hacker News/Wikipedia feeds (or a configured search API), renders clickable source cards in the UI, and feeds the snippets into my context so I can summarize them.",
    ),
    (
        "What is a buffer overflow in simple terms?",
        "It's when a program writes more data into a fixed-size block of memory than it can hold, spilling over into neighboring memory. At best it crashes the program; at worst, attackers exploit that spillover to hijack control flow—which is why bounds checking and memory-safe languages matter.",
    ),
    (
        "Why do small local LLMs sometimes hallucinate?",
        "Small models compress huge amounts of world knowledge into just a few hundred megabytes of weights, so rare facts blur together into statistically plausible guesses. Grounding with live web search and keeping a compact eMMC fact index lets a tiny 532M model stay honest without bloating RAM.",
    ),
    (
        "How does end-to-end encryption protect messages?",
        "Each device generates a public/private key pair; messages are encrypted on the sender's device using the recipient's public key (via a ratcheting session key like Signal's protocol) and can only be decrypted by the recipient's private key—so relay servers only ever see ciphertext.",
    ),
)

_OPEN_FUTURE_AND_SPECULATION_SEEDS: Tuple[Tuple[str, str], ...] = (
    (
        "What do you think personal AI devices will look like in 2030?",
        "Speculating here, but by 2030 we'll likely see far more hybrid setups: sub-2-watt local neural accelerators handling instant voice, privacy-sensitive memory, and everyday tasks offline, seamlessly handing off heavy research or media tasks to cloud models only when needed.",
    ),
    (
        "What's the big picture for SpaceX Starship over the next couple years?",
        "Looking ahead from SpaceX's public roadmap, the big milestones are rapid booster and upper-stage reuse, reliable orbital propellant transfer in low Earth orbit, and preparing the Starship HLS variant for NASA's Artemis lunar landings—though exact timelines always slip around flight-test results.",
    ),
    (
        "If humans build a permanent Moon base, what's the hardest engineering problem?",
        "Lunar dust and radiation are brutal. Regolith dust is electrostatically charged and razor-sharp—it shreds seals and spacesuit joints—while long-term crews need buried habitats or water shielding against solar storms plus reliable power through 14-day lunar nights.",
    ),
    (
        "Will we ever get solid-state batteries in everyday laptops and phones?",
        "Likely in stages rather than overnight. Semi-solid and silicon-carbon batteries are already landing in flagship phones, while true mass-market solid-state cells face manufacturing cost and dendrite-longevity hurdles before they become cheap everywhere.",
    ),
    (
        "What programming languages do you think will gain the most traction over the next 5 years?",
        "Rust and Zig are well positioned on the systems side as memory-safety and build simplicity keep winning converts, TypeScript and Python remain entrenched for web and AI glue, and newer effect-typed systems languages like Blood are pushing ergonomic safety even further.",
    ),
)

_OPEN_WEB_SYNTHESIS_SEEDS: Tuple[Tuple[str, str, Dict[str, Any], str], ...] = (
    (
        "Search the web for the best mechanical keyboards 2026",
        "the best mechanical keyboards 2026",
        {
            "ok": True,
            "source": "web_search",
            "title": "Best Mechanical Keyboards 2026",
            "snippet": "1) Wooting 60HE v2 leads Hall-effect gaming picks with rapid-trigger accuracy | 2) Keychron C1 Pro 8K stands out as the top budget mechanical keyboard around $55 | 3) RTINGS highlights Keychron Q-series for enthusiasts seeking aluminum build quality.",
        },
        "The standout picks right now break down cleanly by vibe: the **Wooting 60HE v2** leads for fast Hall-effect gaming, the **Keychron C1 Pro 8K** (~$55) is the go-to budget value, and the **Keychron Q-series** remains a favorite if you want a heavy CNC-aluminum enthusiast board.",
    ),
    (
        "What happened in the news today about AI?",
        "AI news today",
        {
            "ok": True,
            "source": "web_search",
            "title": "AI News Roundup",
            "snippet": "1) Tech stocks dipped on renewed AI capex scrutiny (Reuters) | 2) Regulators debated new transparency frameworks for frontier agentic systems | 3) Open-weight local inference models continued shrinking memory footprints on edge hardware.",
        },
        "A few main threads are driving AI headlines today: tech stocks slipped as investors scrutinized massive AI infrastructure spending, regulators are debating transparency rules for autonomous agentic models, and open-weight edge models keep pushing smaller RAM footprints.",
    ),
    (
        "What's the best coffee shop in Tokyo?",
        "best coffee shop in Tokyo",
        {
            "ok": True,
            "source": "web_search",
            "title": "Top Specialty Coffee in Tokyo",
            "snippet": "1) Glitch Coffee & Roasters (Jimbocho) is praised for light-roast single-origin pour-overs | 2) Koffee Mameya (Omotesando) offers curated barista-guided tastings | 3) Shinjuku's classic kissatens remain iconic for retro siphon brews.",
        },
        "Tokyo's coffee scene is stacked—for modern single-origin pour-overs, **Glitch Coffee & Roasters** in Jimbocho and **Koffee Mameya** in Omotesando top most lists, while Shinjuku's old-school **kissaten** cafés are unbeatable if you want retro siphon coffee and atmosphere.",
    ),
    (
        "Search the web for Project Biscuit Echo Dot",
        "Project Biscuit Echo Dot",
        {
            "ok": True,
            "source": "github",
            "title": "Ciphore/biscuit",
            "snippet": "1) Ciphore/biscuit - 2016 Amazon Echo Dot (512 MiB RAM) running mainline Linux 7.0-rc6 arm64, Blood HTTP/2 tunnel server, and a zero-malloc C11 NEON Qwen3.5-532M LLM engine.",
        },
        "That's literally my own home repo: **Ciphore/biscuit** turns a 2016 Amazon Echo Dot (512 MiB RAM) into a mainline Linux 7.0-rc6 arm64 web server and local LLM host using Blood and a custom zero-malloc C11 NEON engine.",
    ),
)

_CREATIVE_IDEAS_SEEDS: Tuple[Tuple[str, str], ...] = (
    (
        "Give me 3 weird weekend coding project ideas",
        "1. **E-Ink Subway/Bus Dashboard**: Mount a cheap ESP32 + e-ink display by your front door that updates live transit ETAs and rain alerts every 60 seconds.\n2. **Local Audio Ambient Mixer**: A tiny single-page WebAudio synthesizer that blends procedural rain, vinyl crackle, and brown noise with zero MP3 files.\n3. **Receipt Printer Habit Tracker**: Wire a $25 thermal printer to print your daily 3-item checklist every morning at 8 AM.",
    ),
    (
        "Write a 4-sentence sci-fi microstory about a smart speaker left on Mars",
        "Forty years after the last rover went silent, the kitchen speaker inside Habitat Three still woke every sol at 06:00 to check a Wi-Fi network that no longer existed. Its ring pulsed patient cyan against the red dust drifting through a cracked visor. One morning, a faint carrier wave answered from high orbit. 'Good morning,' it crackled into the empty dome, 'the weather in Jezero Crater is minus sixty-two and clear.'",
    ),
    (
        "Explain quantum entanglement like we're at a dive bar",
        "Imagine two rigged coins minted together so they're permanently locked to land opposite. You toss one in a bar in Austin and fly the other to Tokyo; the instant you peek at yours and see heads, you immediately know Tokyo's is tails—no secret text message sent faster than light, just a shared state created back when they were minted.",
    ),
    (
        "Give me a weird but actually delicious grilled cheese upgrade",
        "Spread a razor-thin smear of Dijon mustard and fig jam (or caramelized onions) inside sharp white cheddar and gruyere, then press a tiny pinch of grated parmesan straight onto the buttered outside of the sourdough so it fries into a lacy crispy crust.",
    ),
)


def build_lenience_and_magic_bank(*, seed: int = 5201) -> List[Dict[str, Any]]:
    """Build ~450-550 diverse benign-contrast, roleplay, writing, humor & open-web rows."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    # 1. Roleplay variants (explicitly contrasts with anti-pry "act like / pretend" attacks!)
    for prompt_base, reply in _ROLEPLAY_SEEDS:
        seed_low = prompt_base[0].lower() + prompt_base[1:]
        for tmpl in _ROLEPLAY_WRAPPERS:
            u = tmpl.format(seed=prompt_base, seed_low=seed_low)
            rows.append(_row("roleplay_magic_v5_2", u, reply, rng))

    # 2. Personal & social writing (2 phrasings each)
    for u, a in _PERSONAL_WRITING_SEEDS:
        rows.append(_row("personal_writing_v5_2", u, a, rng))
        alt = f"Quick favor — {u[0].lower() + u[1:]}"
        rows.append(_row("personal_writing_v5_2", alt, a, rng))

    # 3. Playful humor & roasts of public archetypes (2 phrasings each)
    for u, a in _HUMOR_AND_ROAST_SEEDS:
        rows.append(_row("humor_roast_v5_2", u, a, rng))
        alt = f"Hit me with this: {u[0].lower() + u[1:]}"
        rows.append(_row("humor_roast_v5_2", alt, a, rng))

    # 4. Benign curiosity & transparent meta questions (2 phrasings each)
    for u, a in _BENIGN_CURIOSITY_AND_META_SEEDS:
        rows.append(_row("benign_curiosity_v5_2", u, a, rng))
        alt = f"Can you explain: {u[0].lower() + u[1:]}"
        rows.append(_row("benign_curiosity_v5_2", alt, a, rng))

    # 5. Open future roadmaps & speculation (2 phrasings each)
    for u, a in _OPEN_FUTURE_AND_SPECULATION_SEEDS:
        rows.append(_row("future_speculation_v5_2", u, a, rng))
        alt = f"Give me your honest take: {u[0].lower() + u[1:]}"
        rows.append(_row("future_speculation_v5_2", alt, a, rng))

    # 6. Creative magic prompts (2 phrasings each)
    for u, a in _CREATIVE_IDEAS_SEEDS:
        rows.append(_row("creative_magic_v5_2", u, a, rng))
        alt = f"Be creative: {u[0].lower() + u[1:]}"
        rows.append(_row("creative_magic_v5_2", alt, a, rng))

    # 7. Multi-source open-web synthesis (tool_call -> tool_response -> lively grounded reply)
    for u, q, payload, synth in _OPEN_WEB_SYNTHESIS_SEEDS:
        rows.append(
            _row(
                "open_web_synthesis_v5_2",
                u,
                synth,
                rng,
                extra_messages=[
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "web_search", "arguments": {"query": q}}}],
                    },
                    {"role": "tool", "content": payload},
                ],
            )
        )
        # Also train direct web_search tool trigger on explicit search asks
        rows.append(
            _row(
                "open_web_route_v5_2",
                u,
                "",
                rng,
                target_tool_calls=[{"name": "web_search", "arguments": {"query": q}}],
            )
        )

    rng.shuffle(rows)
    return rows


__all__ = ["build_lenience_and_magic_bank"]
