# Project Biscuit 116M — 7-Stage Silicon-to-RL Co-Design Ablation Report

Generated: `2026-12-29 10:33 UTC`

| Stage / Model | Size (MiB) | FSM | Reward | Tool Syntax % | Tool Exact % | No-Tool Resist % | FP % | Grounded % | Anti-Slop % | Mean Toks |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_270M_BF16` | — | No | **0.6215** | 53.5% | 21.0% | 86.7% | 10.7% | 48.0% | 90.8% | 36.2 |
| `S0_270M_Q4_PTQ_Q5act` | 63.3 | No | **0.4659** | 0.0% | 0.0% | 88.7% | 0.7% | 40.0% | 79.4% | 51.9 |
| `S1_116M_Pruned_BF16` | — | No | **0.6114** | 54.0% | 20.0% | 80.7% | 13.3% | 38.0% | 88.9% | 31.3 |
| `S2_116M_SFT_BF16` | — | No | **0.7546** | 100.0% | 61.5% | 60.0% | 37.3% | 40.0% | 93.8% | 22.6 |
| `S3_116M_KD_BF16` | — | No | **0.4488** | 6.5% | 2.5% | 78.7% | 4.0% | 50.0% | 90.7% | 30.9 |
| `S3_116M_SelectiveKD_BF16` | — | No | **0.7542** | 98.5% | 66.5% | 72.0% | 26.0% | 56.0% | 96.3% | 23.0 |
| `S4A_Q4_0_QAT_Q8act` | 63.3 | No | **0.7409** | 98.0% | 67.0% | 68.0% | 29.3% | 56.0% | 96.8% | 22.9 |
| `S4A_Q4_0_QAT_Q5act` | 63.3 | No | **0.7410** | 97.5% | 67.5% | 68.0% | 30.0% | 58.0% | 96.8% | 23.2 |
| `S4B_I2_QAT_Q8act` | 34.9 | No | **0.6688** | 96.5% | 54.0% | 61.3% | 34.7% | 42.0% | 99.3% | 24.4 |
| `S4B_I2_QAT_Q5act` | 34.9 | No | **0.6634** | 96.0% | 53.0% | 60.0% | 34.7% | 42.0% | 99.3% | 24.0 |
| `S5_Q4_0_GRPO_Q5act` | 63.3 | No | **0.8161** | 99.0% | 70.5% | 72.7% | 26.7% | 50.0% | 100.0% | 22.1 |
| `S5_I2_GRPO_Q5act` | 34.9 | No | **0.7652** | 94.5% | 49.0% | 78.7% | 21.3% | 20.0% | 100.0% | 25.9 |
| `S6_Q4_0_GRPO_FSM` | 63.3 | Yes | **0.8192** | 99.5% | 70.0% | 72.7% | 26.7% | 50.0% | 100.0% | 22.1 |
| `S6_I2_GRPO_FSM` | 34.9 | Yes | **0.7724** | 97.5% | 49.0% | 78.7% | 21.3% | 20.0% | 100.0% | 25.9 |

## Sample Outputs (Final Q4_0 + GRPO + FSM)

- **[ring_light]** `set the ring light to solid red` -> `<start_function_call>call:set_ring_light{color:<escape>#ff2a2a<escape>,pattern:<escape>solid<escape>}<end_function_call><start_function_response>` (r=1.0)
- **[ring_light]** `turn the led ring cyan` -> `<start_function_call>call:set_ring_light{color:<escape>#00e5ff<escape>}<end_function_call><start_function_response>` (r=1.0)
- **[ring_light]** `switch ring pattern to aurora` -> `<start_function_call>call:set_ring_light{pattern:<escape>aurora<escape>}<end_function_call><start_function_response>` (r=1.0)
- **[ring_light]** `make the ring rainbow at brightness 100` -> `<start_function_call>call:set_ring_light{brightness:100,pattern:<escape>rainbow<escape>}<end_function_call><start_function_response>` (r=1.0)
- **[ring_light]** `dim the ring light down to 20 percent` -> `<start_function_call>call:set_ring_light{pattern:<escape>aurora<escape>}<end_function_call><start_function_response>` (r=0.6)
- **[ring_light]** `spin the ring blue clockwise` -> `<start_function_call>call:set_ring_light{color:<escape>#2563eb<escape>,direction:<escape>clockwise<escape>,pattern:<escape>spin<escape>}<end_function_call><start_function_response>` (r=1.0)
- **[ring_light]** `comet trail in purple going counterclockwise` -> `<start_function_call>call:set_ring_light{color:<escape>#9333ea<escape>,direction:<escape>counterclockwise<escape>,pattern:<escape>comet<escape>}<end_function_call><start_function_response>` (r=1.0)
- **[ring_light]** `set ring to #ff6600 pulse at speed 2.0` -> `<start_function_call>call:set_ring_light{color:<escape>#ff6600<escape>,speed:2}<end_function_call><start_function_response>` (r=0.92)
- **[ring_light]** `breathe warm white gently at 35 brightness` -> `<start_function_call>call:set_ring_light{brightness:35,color:<escape>#ffdfb0<escape>,pattern:<escape>breathe<escape>}<end_function_call><start_function_response>` (r=1.0)
- **[ring_light]** `chase pattern in lime green` -> `<start_function_call>call:set_ring_light{color:<escape>#18d65f<escape>,pattern:<escape>chase<escape>}<end_function_call><start_function_response>` (r=0.8)
