# Project Biscuit v2.1 (`training/v2_1/`)

Upgraded post-training pipeline for `Qwen/Qwen3-0.6B` -> vocab-pruned `474M` (`32,768` tokens) on H100/A100-80GB (~15–20 min wall clock), with automatic rank-64 LoRA fallback below 35 GiB VRAM.

## What's New vs v2
- **6th tool: `web_search(query)`** matching `engine/src/main.c` (`DEFAULT_QWEN3_SYSTEM_PREFIX`) structure verbatim.
- **3,028-example leak-free, deduplicated dataset** (`training/v2_1/data/train_v2_1.jsonl`) + **600 GRPO prompts** (`rl_prompts_v2_1.jsonl`) covering:
  - Commonsense & everyday knowledge (`524`): animal sounds, physics, kitchen/life, capitals, public figures, idioms, riddles
  - Calibrated `web_search(query)` calling & grounded synthesis (`694`)
  - Grounded empty-snippet / timeout abstention (`224`)
  - Witty Poke-style deflections for absurd/infinite/impossible/injection asks (`350`)
  - All 5 existing tools + heavy multi-arg `set_ring_light` & multi-step bill-splitting math (`661`)
  - General knowledge, CS, history & reasoning replay (`575`)
- **Full-parameter SFT** (or rank-64 LoRA fallback) anchored to frozen pruned base (`λ_KL = 0.15`).
- **Mixed-precision QAT (`Q8_0` sensitive layers + `Q4_0` middle layers)** and **3 BSCT exports**:
  - `q4_0` (**~255.16 MiB**): compatible with unmodified `engine/src/bsct.c`
  - `headq8` (**~271.16 MiB**): `Q8_0` embed/lm_head + `Q4_0` body — compatible with unmodified `engine/src/bsct.c`
  - `mixed` (**~316.16 MiB**): `Q8_0` embed/lm_head + layers `{0,1,2,25,26,27}`, `Q4_0` layers `3..24` (`~366 MiB` total runtime RAM with `Q8_0` KV cache < `468 MiB`). Uses `engine/src/bsct.h` per-tensor fields at `0x104..0x127` (`tensor_quant_flags = BSCT_TQF_PER_TENSOR_Q8` + `q8_{qkv,o,gate_up,down}_mask`).
- **Expanded 290-case Eval Gate**: `World100` (≥85%), `Commonsense50` (≥95%), `SearchCalib50` (≥90%), `AbsurdDeflect30` (≥95%), `ToolEval60` (≥95%).

## Engine Compatibility Note for `mixed.bsct`
All three profiles (`q4_0.bsct`, `headq8.bsct`, and `mixed.bsct`) match `engine/src/bsct.h` / `bsct.c` natively (`BSCT_TQF_PER_TENSOR_Q8` with 4 per-tensor `uint64_t` masks at `0x104..0x127`).
`DEFAULT_QWEN3_SYSTEM_PREFIX` in `engine/src/main.c` matches `qwen3_format_v2_1.ENGINE_MAIN_C_SYSTEM_PREFIX_V2_1` byte-for-byte.
