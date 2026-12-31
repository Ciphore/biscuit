# Project Biscuit

A 2016 Amazon Echo Dot (4× Cortex-A53, 512 MiB RAM, running on a power brick over 5 GHz Wi-Fi) serving live public traffic at [biscuit.ciphore.com](https://biscuit.ciphore.com/) and an on-device 532M language model at [/ai](https://biscuit.ciphore.com/ai).

Nothing is proxied to a cloud backend. The Echo Dot boots mainline `aarch64` Linux `7.0.0-rc6`, terminates the Cloudflare Tunnel TLS 1.3 + HTTP/2 connection in a clean-room zero-GC [Blood](https://github.com/anomalyco/blood) server, controls its physical 12-LED ring and ambient light sensor, and runs `Qwen3.5-532M` locally in pure C11 NEON.

| | Current Live Stack |
|---|---|
| **Live Site** | [biscuit.ciphore.com](https://biscuit.ciphore.com/) · Chat: [biscuit.ciphore.com/ai](https://biscuit.ciphore.com/ai) |
| **Latest Model** | [Ciphore/biscuit-qwen35-532m](https://huggingface.co/Ciphore/biscuit-qwen35-532m) (`v5.1`, `299 MiB` `W4A5 + MTP-1`, Apache-2.0) + `biscuit-facts.bfix` (`14.3 MiB`) |
| **Web Server** | `blood-biscuit` (Full-LTO + PGO, `2.4 MiB` static binary, `3.6 MiB` RSS, `39 µs` CPU/req, `7,176 req/s` peak) |
| **AI Runtime** | `biscuit-llm` (pure C11 ARMv8.0-A NEON, `~10 tok/s`, `~320 MiB` free RAM, `0` major page faults) |
| **Hardware** | Echo Dot 2nd Gen (`RS03QR`), MT8163 4× Cortex-A53 @ 1.5 GHz (undervolted), 512 MiB RAM, 4 GB eMMC |

## Quickstart (`biscuit-llm`)

Build the local C11 inference engine and run the latest model weights on macOS or Linux:

```bash
make -C engine native && make -C engine test
hf download Ciphore/biscuit-qwen35-532m biscuit-qwen35-532m-v5_1-poke-q4_0-fp16dn-mtp1.bsct biscuit-facts.bfix --local-dir .
./engine/build/biscuit-llm \
  --model biscuit-qwen35-532m-v5_1-poke-q4_0-fp16dn-mtp1.bsct \
  --flash-index biscuit-facts.bfix \
  --system-prefix --max-seq 1024 --mtp-draft 1 \
  --prompt "Make the ring cyan aurora"
```

## How It Works

```text
Internet ──▶ Cloudflare Edge ──(TLS 1.3 + H2 + Cap'n Proto RPC over Wi-Fi)──▶ biscuit-blood-arm64 (3.6 MiB RSS)
                                                                                  ├── / & /api/*  (telemetry, I²C LED ring, ALS, PMUv3)
                                                                                  └── /api/ai/*   ──(loopback SSE)──▶ biscuit-llm-arm64 (C11 NEON)
                                                                                                                        ├── Qwen3.5-532M (W4A5 + MTP-1)
                                                                                                                        ├── BFIX v1 eMMC Flash (124k facts)
                                                                                                                        └── Live web search & tools
```

### Web Server (`blood-biscuit/`)

Instead of running the ~25 MiB `cloudflared` binary, `blood-biscuit` (and its Rust counterpart `rust-biscuit`) speaks Cloudflare Tunnel's wire protocol directly — DNS SRV discovery, TLS 1.3, role-inverted HTTP/2, and hand-encoded Cap'n Proto session registration — with primed HPACK fast paths and direct hardware access (I²C LED ring, TSL2584TSV ambient light sensor with ring-leakage compensation, `evdev` volume buttons, PMUv3 counters, and `mtk-wdt`).

Live public benchmarks against `https://biscuit.ciphore.com/` over 5 GHz Wi-Fi (paired A-B-C-C-B-A runs; raw logs in [`research/`](research/)):

| Engine | Binary | Mixed CPU/req | Peak RSS | `/healthz` Ceiling | Errors |
|---|---:|---:|---:|---:|---:|
| Patched Go 1.27 (`fused`) | 24.9 MiB | 0.546 ms | 107.4 MiB | 5,390 avg (5,510 peak) | 0 |
| Rust (`LTO + PGO`) | 3.0 MiB | 0.149 ms | 6.5 MiB | 5,111 avg (6,052 peak) | 0 |
| **Blood (`Full-LTO + PGO`)** | **2.4 MiB** | **0.095 ms** (`39 µs` `/healthz`) | **3.6 MiB** | **5,669 avg (7,176 peak)** | **0** |

At `1,000 req/s` sustained mixed traffic over 3 minutes, Blood completes `180,000 / 180,000` requests with `0` errors while leaving `~90%` of the CPU idle at `~49 °C`.

### On-Device AI (`engine/`)

`biscuit-llm` is a dependency-free C11 runtime targeting ARMv8.0-A Cortex-A53 (`0` LSE, `0` dotprod, `0` FP16 ALU instructions):

- **Hybrid architecture**: `Qwen3.5-532M` (18 Gated DeltaNet layers + 6 GQA layers + native `MTP-1` draft head, pruned `32,768` vocab) in `299 MiB` `W4A5` format (`1,024` context, `~320 MiB` `MemAvailable` free on the 512 MiB SoC).
- **Zero thrashing**: Disk-spilled `O_DIRECT` prefix snapshots and a register-resident NEON `MTP-1` verify kernel eliminate eMMC page-cache eviction (`0` warm major page faults).
- **Instant offline facts + live web search**: A `14.3 MiB` LZ4 eMMC index (`biscuit-facts.bfix`, `124,428` keys, `1–3 ms` lookups) paired with overlapped HTTPS web search (Bing/Google News RSS, Hacker News, GitHub, Wikipedia/Wikidata, plus optional `BRAVE_SEARCH_API_KEY`, `TAVILY_API_KEY`, `SERPER_API_KEY`, or `SEARXNG_URL` in `/data/local/ai/search.env`).
- **Interactive chat & widgets**: Streams tokens, clickable web source citations, audio previews, YouTube embeds, images, weather/AQI, stock/crypto quotes, recipes, math, and live Echo Dot LED ring commands at `/ai`.

## Repository Layout

```text
blood-biscuit/   Live production web server & clean-room Cloudflare Tunnel in Blood
engine/          Pure C11 / ARMv8.0-A NEON LLM inference engine (biscuit-llm) & tools
server/          Embedded frontend assets (index.html, ai.html) & earlier Go implementation
rust-biscuit/    Clean-room Rust Cloudflare Tunnel & site server (comparison build)
myaku-arm64/     Linux ARM64 port of the Myaku M:N fiber runtime for Blood
training/        Data generation, distillation/QAT training scripts, BSCT exporter & evals
research/        Raw shootout logs, soak benchmarks, and kernel/tunnel notes
```

## Building & Testing

**C11 AI engine (`engine/`):**
```bash
make -C engine native && make -C engine test   # local build + unit/tool tests
make -C engine aarch64                        # static Cortex-A53 musl build + ISA check
```

**Blood web server (`blood-biscuit/`):**
```bash
cd blood-biscuit
blood test      # 157 unit tests
./build.sh      # embeds server/static/*.html, builds static arm64 binary, verifies 0 LSE
```

**Rust comparison server (`rust-biscuit/`):**
```bash
cd rust-biscuit && cargo test && ./build.sh
```

**Regenerating compressed UI assets (`server/static/`):**
```bash
brotli -q 11 -c server/static/index.html > server/static/index.html.br
brotli -q 11 -c server/static/ai.html > server/static/ai.html.br
```

> Device eMMC backups, SSH keys, tunnel tokens, and API keys are gitignored and intentionally excluded from this repository.
