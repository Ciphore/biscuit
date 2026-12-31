"""Project Biscuit v5.2 ("Magic + Lenience + Open Web") Training Package.

Prepared locally (zero Colab execution yet) to rebalance v5.1 Poke-GigaBrain:
  - Eliminates false-positive guardrail refusals on harmless roleplay, creative
    writing, personal texts, dark humor, roasts, and benign how-it-works asks.
  - Reduces refusal/deflection training mass (~20% -> ~6%) and replaces raw
    `ce_only` on anti-pry/clapback with KL-anchored distillation so the 532M
    weights stay expressive and generalize cleanly.
  - Boosts GeneralQA, WritingCode, multi-source web-search synthesis, and
    conversational "AI magic" while preserving 0 prompt leaks & 0 corporate slop.
"""
