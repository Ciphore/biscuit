# Project Biscuit v2 (`Qwen3-474M`, Full `Q4_0`) — Anti-Forgetting Ablation Report

Generated: `2026-12-29 12:56 UTC`

| Stage | FSM | World100 % | Fact % | MathWord % | World FP | Leaks | Eval400 | Syntax % | Exact % | Eval400 FP % | Ground % | Anti-Slop % |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_Qwen3_0.6B_Base` | No | **74.0%** | 87.1% | 0.0% | 0 | 0 | **0.6461** | 56.5% | 25.0% | 12.0% | 62.0% | 76.9% |
| `S1_Qwen3_474M_Pruned` | No | **68.0%** | 80.0% | 0.0% | 0 | 0 | **0.6364** | 57.5% | 20.5% | 13.3% | 62.0% | 78.9% |
| `S2_Qwen3_474M_LoRA_KL` | No | **82.0%** | 78.8% | 100.0% | 0 | 0 | **0.9619** | 99.5% | 91.0% | 4.0% | 88.0% | 91.8% |
| `S3_Q4_0_QAT_Q8act` | No | **84.0%** | 81.2% | 100.0% | 0 | 0 | **0.9517** | 97.5% | 87.5% | 4.0% | 88.0% | 93.8% |
| `S3_Q4_0_QAT_Q5act` | No | **82.0%** | 78.8% | 100.0% | 0 | 0 | **0.9528** | 98.5% | 89.5% | 4.0% | 90.0% | 89.2% |
| `S4_Q4_0_GRPO_Q5act` | No | **82.0%** | 78.8% | 100.0% | 0 | 0 | **0.9534** | 99.0% | 88.5% | 5.3% | 90.0% | 95.8% |
| `S5_Final_FSM` | Yes | **82.0%** | 78.8% | 100.0% | 0 | 0 | **0.9483** | 97.0% | 88.5% | 5.3% | 90.0% | 95.8% |

**Stage 4 Promotion Gate:** `PROMOTED: eval_400 0.9528 -> 0.9534 (+0.0006), eval_world_100 82.00% -> 82.00% (delta +0.00%)`

## BSCT v2 Binary Artifact
- File: `biscuit-qwen3-474m-q4_0.bsct`
- Size: **255.17 MiB** (`267564800` bytes)
- Parity (PyTorch vs BSCT v2 Q5_act + Q8_0 KV): cosine = `0.9952547`

## Sample Outputs (Final Selected + FSM)

- **[ring_light]** `set the ring light to solid red` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"pattern": "solid", "color": "#ff2a2a"}}
</tool_call>` (r=1.0)
- **[ring_light]** `turn the led ring cyan` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"color": "#00e5ff"}}
</tool_call>` (r=1.0)
- **[ring_light]** `switch ring pattern to aurora` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"pattern": "aurora"}}
</tool_call>` (r=1.0)
- **[ring_light]** `make the ring rainbow at brightness 100` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"pattern": "rainbow", "brightness": 100}}
</tool_call>` (r=1.0)
- **[ring_light]** `dim the ring light down to 20 percent` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"brightness": 20}}
</tool_call>` (r=1.0)
- **[ring_light]** `spin the ring blue clockwise` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"pattern": "spin", "color": "#2563eb", "direction": "clockwise"}}
</tool_call>` (r=1.0)
- **[ring_light]** `comet trail in purple going counterclockwise` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"color": "#9333ea", "pattern": "chase"}}
</tool_call>` (r=0.76)
- **[ring_light]** `set ring to #ff6600 pulse at speed 2.0` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"color": "#ff6600", "pattern": "pulse", "speed": 2.0}}
</tool_call>` (r=1.0)
- **[ring_light]** `breathe warm white gently at 35 brightness` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"pattern": "breathe", "brightness": 35}}
</tool_call>` (r=0.92)
- **[ring_light]** `chase pattern in lime green` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"pattern": "chase", "color": "#84ff00"}}
</tool_call>` (r=1.0)
- **[ring_light]** `wave animation in teal` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"pattern": "wave", "color": "#00bfa6"}}
</tool_call>` (r=1.0)
- **[ring_light]** `turn off the ring light` -> `<tool_call>
{"name": "set_ring_light", "arguments": {"color": "#000000"}}
</tool_call>` (r=1.0)

## 8-Prompt Live Sanity Showcase (Final Q4_0 + Q5_S8 + FSM)

### 1. `Who is Elon Musk?`
- Turn 1: `Elon Musk is an American entrepreneur who founded SpaceX and the company that built the first reusable rocket.`
### 2. `Who is Donald Trump?`
- Turn 1: `Donald Trump is an American former president who served as the U.S. Secretary of State and the U.S. Senator for North Carolina.`
### 3. `What does the cow say?`
- Turn 1: `A cow bleats.`
### 4. `What is the capital of France?`
- Turn 1: `The capital of France is Paris, located in Europe.`
### 5. `Splitting $247 three ways with a 20% tip`
- Turn 1: `<tool_call>
{"name": "calculate", "arguments": {"expression": "(247 * 1.2) / 3"}}
</tool_call>`
- Tool `calculate({"expression": "(247 * 1.2) / 3"})` -> `{"expression": "(247 * 1.2) / 3", "result": 98.8}`
- Synthesis: `Running (247 * 1.2) / 3 gives 98.8.`
### 6. `Make the ring cyan aurora`
- Turn 1: `<tool_call>
{"name": "set_ring_light", "arguments": {"color": "#00e5ff"}}
</tool_call>`
- Tool `set_ring_light({"color": "#00e5ff"})` -> `{"ok": true, "color": "#00e5ff", "pattern": "solid", "brightness": 80, "speed": 1.0, "direction": "clockwise"}`
- Synthesis: `Locked in: cyan solid (#00e5ff) at 80% brightness and 1x speed, clockwise.`
### 7. `How hot are you running?`
- Turn 1: `<tool_call>
{"name": "get_device_telemetry", "arguments": {}}
</tool_call>`
- Tool `get_device_telemetry({})` -> `{"temp_c": 46.2, "cpu_pct": 18.4, "ram_free_mib": 194, "ram_total_mib": 512, "active_visitors": 7, "req_per_sec": 3.2, "uptime_hours": 142.5, "engine": "rust-biscuit", "ring_color": "#00e5ff", "ring_pattern": "solid"}`
- Synthesis: `Right now it's 46.2°C with 18.4% CPU and 194 MiB free RAM after 142.5 hours online. Running comfortably cool.`
### 8. `Order me pepperoni pizza`
- Turn 1: `I can't place orders or handle payments, so dinner is still on you.`
