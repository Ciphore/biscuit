"""Project Biscuit v2.1 — Upgraded Qwen3-474M Post-Training Pipeline.

Adds calibrated ``web_search(query)`` lookup & grounded abstention, sharp
commonsense recall, witty Poke-style deflections for absurd/infinite asks,
full-parameter (or rank-64 LoRA fallback) SFT with frozen-base KL anchor,
mixed-precision Q8_0/Q4_0 QAT & export, and expanded 290-case eval gates.
"""

from __future__ import annotations

__all__ = [
    "qwen3_format_v2_1",
    "bsct_v2_1",
    "eval_v2_1",
    "build_dataset_v2_1",
    "train_v2_1",
]
