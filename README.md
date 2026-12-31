<p align="center">
  <a href="https://biscuit.ciphore.com/">
    <img src="docs/hero-banner.png" alt="Project Biscuit — A 2016 Echo Dot serving 7,176 req/s and a 532M LLM over 5 GHz Wi-Fi" width="100%">
  </a>
</p>

<p align="center">
  <strong><a href="https://biscuit.ciphore.com/">Live Site</a></strong>
  &nbsp;&middot;&nbsp;
  <strong><a href="https://biscuit.ciphore.com/ai">Chat with Biscuit (/ai)</a></strong>
  &nbsp;&middot;&nbsp;
  <a href="https://huggingface.co/Ciphore/biscuit-qwen35-532m">Model Weights (HF)</a>
  &nbsp;&middot;&nbsp;
  <a href="research/shootout-20261229-v3/">Shootout Logs</a>
  &nbsp;&middot;&nbsp;
  <a href="PROJECT-BISCUIT-WEEKEND-ENGINEERING-MEMORY.md">Engineering Memory</a>
</p>

---

A 2016 Amazon Echo Dot 2nd Generation (`biscuit`) was supposed to sit on a kitchen counter, listen for a wake word, and forward audio to AWS. It has four in-order Cortex-A53 cores from a decade ago, 512 MiB of LPDDR3, 4 GB of eMMC, and no Ethernet port.

This one sits on a power brick over residential 5 GHz Wi-Fi, boots a custom mainline `aarch64` Linux `7.0.0-rc6` kernel, terminates its own Cloudflare Tunnel inside a `3.3 MiB` clean-room [Blood](https://github.com/anomalyco/blood) binary (no `cloudflared`, no `curl`, no garbage collector), lets strangers on the internet paint its physical 12-LED ring, reads its own ambient light sensor and Cortex-A53 PMUv3 counters, and runs a 532M-parameter language model locally in pure C11 NEON.

Nothing is proxied to a cloud box or hidden behind a real server. Is a $10 smart speaker good production infrastructure? Obviously not — that's the entire point. When you only have 468 MiB of usable RAM, a plastic thermal envelope, and a MediaTek Wi-Fi chip that tops out around 6,000 IRQs/sec, you don't get to hand-wave overhead. Every megabyte, syscall, and microsecond has to justify its existence.

<table>
  <tr>
    <td width="50%">
      <a href="https://biscuit.ciphore.com/">
        <img src="docs/screenshot-home.png" alt="Live Echo Dot control room at biscuit.ciphore.com" width="100%">
      </a>
      <p align="center"><sub><strong>Control Room (<code>/</code>)</strong> — live 12-LED ring, PMUv3 counters, CPU/RAM/I/O telemetry</sub></p>
    </td>
    <td width="50%">
      <a href="https://biscuit.ciphore.com/ai">
        <img src="docs/screenshot-ai.png" alt="On-device Qwen3.5-532M chat with live Coinbase and Open-Meteo tools at biscuit.ciphore.com/ai" width="100%">
      </a>
      <p align="center"><sub><strong>On-Device AI (<code>/ai</code>)</strong> — local <code>Qwen3.5-532M</code> calling live APIs via Blood TLS 1.3</sub></p>
    </td>
  </tr>
</table>

---

## What We're Fighting Against

| Constraint | Reality on the Puck |
|---|---|
| **Device** | Amazon Echo Dot 2nd Gen (`RS03QR`, codename `biscuit`, MediaTek MT8163V/B) |
| **CPU** | 4× Cortex-A53 (`ARMv8.0-A` + `aes pmull sha1 sha2 crc32` — **no LSE atomics, no dotprod, no FP16 ALU**) |
| **Clock / Thermal** | Stock `1.3 GHz` → thermal-governed `1.5 GHz @ 1.375 V` undervolt (`~46–49 °C` under heavy soak) |
| **Memory** | `512 MiB` LPDDR3 (`~468 MiB` usable; `/tmp` is RAM-backed rootfs) |
| **Network** | 5 GHz Wi-Fi over a home uplink (power brick only; MT6625L HIF caps near `~5.3k–6.0k IRQs/s`) |
| **OS** | Mainline `aarch64` Linux `7.0.0-rc6` (stock Fire OS and 32-bit ARMv7 kernel replaced; full eMMC backup kept) |
| **Peripherals** | `IS31FL3236A` 12× RGB LED ring (I²C), `TSL2584TSV` ambient lux sensor, `gpio-keys` (`+`/`−`), `mtk-wdt` (31 s) |

> **Why switching to 64-bit mattered immediately:** the stock 32-bit ARMv7 kernel couldn't expose the MT8163's optional ARMv8 crypto extensions, capping software AES-128-GCM at ~3.5 MB/s per core. Booting mainline `aarch64` lit up `aes` and `pmull` in `/proc/cpuinfo` and gave an instant **+31% same-kernel public throughput jump** (`1.63k → 2.14k req/s`) before we even touched the server architecture.

---

## Architecture: Two Processes, Zero Cloud Backend, Zero `curl`

<p align="center">
  <img src="docs/architecture.svg" alt="Project Biscuit two-process architecture inside the 512 MiB Echo Dot" width="100%">
</p>

The system intentionally splits across **two static musl binaries** (`4.26 MiB` total on disk) instead of jamming everything into one process or leaning on stock daemons:

### 1. `blood-biscuit/` — Clean-Room Tunnel, Site Server & Pooled TLS 1.3 Egress (`3.3 MiB`)

Originally, the Echo Dot ran `cloudflared` (~25 MiB Go binary, peaking at `107.4 MiB` RSS) talking over a Unix socket to a Go HTTP server. Even after fusing them into a single patched Go 1.27 binary, the Go runtime and GC still ate ~25 MiB on disk and >100 MiB under load.

So we wrote a clean-room Cloudflare Tunnel client and web server from scratch in **[Blood](https://github.com/anomalyco/blood)** (`v0.0.26`, Full-LTO + hardware PGO, zero GC, `0` ARMv8.2 LSE instructions, `2,306` ARMv8 hardware crypto instructions):

- **Direct Cloudflare Tunnel wire protocol**: DNS SRV edge discovery, pure-Blood TLS 1.3, role-inverted HTTP/2, hand-encoded Cap'n Proto RPC session registration, primed HPACK fast paths, cross-TLS-record response coalescing, and a zero-stack `epoll` SSE spectator reactor (`+2.1 KB` per live viewer).
- **Direct hardware control**: drives the 12-LED I²C ring at 80 ms/frame, reads calibrated room lux from the `TSL2584TSV` (with ring-leakage compensation so the LEDs don't blind the sensor), listens to the physical `+`/`−` volume buttons via `evdev`, samples hardware Cortex-A53 PMUv3 counters via `perf_event_open`, and pets the 31 s `mtk-wdt` watchdog.
- **Loopback-only Pooled TLS 1.3 Egress Gateway (`127.0.0.1:8083`)**: the last architectural eyesore was `biscuit-llm` (a ~322 MiB `mmap`'d multithreaded process) calling `fork()` + `execv()` on a **9.8 MiB static `curl` binary** across 41 HTTPS call sites — re-parsing a 185 KiB CA bundle and cold-handshaking TLS from scratch on every tool call, while forcing Open-Meteo onto plaintext HTTP port 80. Now all 28 external API hosts (including Open-Meteo upgraded to HTTPS and streaming gzipped YouTube search with early cutoff) route over loopback `:8083` through Blood's shared `http.Client.Reactor` keep-alive pool, 5-minute DNS cache, single boot-time X.509 `TrustStore`, and fail-closed RFC 6890 SSRF filter. `/data/local/ai/curl` is gone from the Echo Dot (`−9.0 MiB` deployed footprint, `20–35 ms` warm fetches, `+188 KiB` `RssAnon`, `0` errors).

> *Note on GitHub's language bar:* `blood-biscuit/src/` is ~12.3k lines of handwritten `.blood` code, though GitHub Linguist doesn't recognize `.blood` yet while [github-linguist/linguist#8427](https://github.com/github-linguist/linguist/pull/8427) is open. Vendored packages and generated assets are tagged in [`.gitattributes`](.gitattributes) so the breakdown stays honest once it lands.

### 2. `engine/` — Pure C11 ARMv8.0-A NEON Inference (`biscuit-llm`, `956 KiB`)

Networking, TLS, and hardware glue belong in Blood; raw Cortex-A53 matrix math stays in dependency-free C11 with `<arm_neon.h>` intrinsics (`vld4_s8`, `vuzp`, register-resident `MTP-1` verify LUTs) and **process-level OOM isolation** so a heavy AI burst can never take down the web server:

- **Model**: [Ciphore/biscuit-qwen35-532m](https://huggingface.co/Ciphore/biscuit-qwen35-532m) (`v5.1 Poke-GigaBrain`, Apache-2.0) — a hybrid `Qwen3.5-532M` (18 Gated DeltaNet layers + 6 GQA layers + native `MTP-1` speculative draft head, pruned `32,768` vocab) packed into **`299 MiB` `W4A5`**.
- **How 299 MiB fits with ~320 MiB `MemAvailable` free**: weights stay clean file-backed `mmap` pages (reclaimable by the kernel) while non-reclaimable anonymous heap/KV/arenas are kept minimal. Disk-spilled **`O_DIRECT` prefix snapshots** prevent eMMC page-cache eviction during prefill (`0` warm major page faults) while sustaining **`~10 tok/s`** steady-state decode.
- **Zero-RAM Offline Flash Encyclopedia (`biscuit-facts.bfix`)**: a `14.3 MiB` LZ4-compressed eMMC index (`124,428` keys, `0.033 ms` p50 index lookup / `1–3 ms` end-to-end) paired with overlapped live web search (Coinbase, Open-Meteo, Wikipedia/Wikidata, Bing/Google News RSS, Hacker News, GitHub, YouTube, plus optional Brave/Tavily/Serper/SearXNG keys in `/data/local/ai/search.env`).
- **Interactive `/ai` Studio**: streams tokens alongside rich SSE widgets (tickers, clickable web citations, audio previews, YouTube embeds, weather/AQI, math, recipes, and direct LED ring control).
- **Strict Cortex-A53 ISA gate**: `make -C engine aarch64` disassembles the final binary and fails the build if a single ARMv8.2 `LSE`, `DOT`, `I8MM`, or `FP16` ALU instruction slips in.

---

## Live Benchmarks (Real 5 GHz Wi-Fi & Cloudflare Edge)

<p align="center">
  <img src="docs/shootout.svg" alt="Project Biscuit 3-way web server shootout and Pure-Blood TLS 1.3 egress benchmark" width="100%">
</p>

All web server numbers below were measured against the live public hostname `https://biscuit.ciphore.com/` over 5 GHz Wi-Fi and the real Cloudflare edge using paired `A-B-C-C-B-A` ordering to cancel RF and edge drift (raw logs in [`research/shootout-20261229-v3/`](research/shootout-20261229-v3/) and [`research/bench-20261230-blood-fetch-gw/summary.txt`](research/bench-20261230-blood-fetch-gw/summary.txt)):

| Engine | Binary | Mixed CPU/req | `/healthz` CPU & Cycles | Peak RSS | `/healthz` Ceiling | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Patched Go 1.27 (`fused`) | `24.9 MiB` | `0.546 ms` | `0.321 ms` | `107.4 MiB` | `5,390 avg` (`5,510 peak`) | `0` |
| Rust (`Fat-LTO + PGO`) | `3.0 MiB` | `0.149 ms` | `0.083 ms` · `75.8k cyc` | `6.5 MiB` | `5,111 avg` (`6,052 peak`) | `0` |
| **Blood (`Full-LTO + PGO`)** | **`2.4 MiB`*** | **`0.095 ms`** | **`39.1 µs` · `27.9k cyc`** | **`3.6 MiB`** | **`5,669 avg` (`7,176 peak`)** | **`0`** |

<sub>*`2.4 MiB` in the `v4.3` shootout; `3.3 MiB` in `v4.4` after embedding the full pure-Blood TLS 1.3 egress gateway that replaced the `9.8 MiB` static `curl` binary (`13.25 → 4.26 MiB` total deployed footprint).</sub>

- **3-minute sustained public soak (`1,000 req/s` mixed)**: `180,000 / 180,000 OK`, `0` errors, `3.2–3.8 MiB` RSS, **`~90%` CPU idle** at `~49 °C`.
- **Myaku-ARM64 M:N fibers ([`myaku-arm64/`](myaku-arm64/))**: ported Blood's stackful M:N fiber runtime to Linux `arm64`, fixed a 25-hour-equivalent `+19.8%` fiber-ring RSS leak, and held `1,000 / 1,000` live SSE connections in `13.5 MiB` (`+14.3 KB/conn`) vs Go's `32.7 MiB`.
- **Cortex-A53 NEON micro-kernels**: up to **`8.92×`** faster (`vec_gelu_tanh_mul` `0.2615 → 0.0293 ms` via NEON Cody-Waite + Estrin, max error `4.77e-7`) and **`1.95×`** faster end-to-end across 9 live HTTPS API calls on the Blood egress gateway (Wikipedia `170 → 20 ms`, Open-Meteo `210 → 32 ms`, Coinbase `130 → 23 ms`).

---

## The Graveyard of Bad Ideas

Half of constraint engineering is testing the "obvious" textbook optimization, watching it regress on real hardware, and throwing it away with receipts:

| Idea We Tested | What Actually Happened on the Echo Dot |
|---|---|
| **TCP BBR** | `2.5×` worse p99 tail latency (`1,677 ms` vs `660 ms`) and `−15%` throughput vs `cubic` in paired A-B-B-A runs. On `pfifo_fast`, BBR's software hrtimer pacing fragmented 5 GHz Wi-Fi A-MPDU aggregation bursts. |
| **QUIC / PQC tunnel** | Higher Cortex-A53 CPU cost per packet than HTTP/2 over TCP. Reverted to `http2`. |
| **`io_uring` poll buffers** | Slower than plain `epoll` when you only multiplex 4 persistent tunnel sockets. |
| **ChaCha20-only TLS 1.3** | `6×` faster in software on ARMv7 (`20` vs `3.5 MB/s`), immediately rejected by Cloudflare's edge handshake. Solved properly by moving to `aarch64` to unlock hardware AES/PMULL. |
| **`h2c` over Unix socket** | Collapsed origin traffic onto one socket; slower and noisier than HTTP/1.1 keep-alive. |
| **`TCP_QUICKACK`** | Generated `+36%` more TX packets and choked half-duplex Wi-Fi. |
| **8 HA tunnel connections** | Edge collisions and `−13.5%` throughput vs 4 HA connections. |
| **`irq206` (`AHB_SLAVE_HIF`) pinning** | No consistent gain over Linux scheduling — and proved the Wi-Fi HIF interrupt rate (`~5.3k–6.0k IRQs/s` with `>80%` CPU still idle) is the true physical ceiling. |
| **`vzip` / `vqtbl` NEON tricks** | Triggered Cortex-A53 permute-unit contention in `kernels.c`; caught by `--bench-kernels` and reverted. |
| **`GOGC=800`** | Promptly OOM-killed the 512 MiB speaker under burst load. |

<details>
<summary><strong>How we got here — Fire OS to Blood v4.4 + Qwen3.5-532M (10 stages)</strong></summary>

1. **Stock Fire OS → Minimal Linux**: backed up the full eMMC, stripped Amazon services, kept physical rollback paths.
2. **Work reduction first**: Cloudflare edge cache rules (`60s` shell, `2s` public pulse), jittered crowd-adaptive browser polling (`3s → 15s`), and `POST /api/visit` bootstrap coalescing.
3. **ARMv7 `cloudflared` surgery**: patched upstream `zerolog` level-filtering bug (~8% CPU burned formatting discarded debug logs) → `~1.63k req/s`.
4. **Mainline `aarch64` Linux `7.0-rc6`**: booted 64-bit kernel, unlocked ARMv8 `aes`/`pmull` (`+31%` throughput), brought up MT6625L 5 GHz Wi-Fi, I²C LED ring, and unattended cold boot.
5. **Silicon tuning**: thermal-governed `1.5 GHz @ 1.375 V` undervolt, Cortex-A53 PMUv3 counters, ring-compensated `TSL2584TSV` lux, `mtk-wdt` 31 s watchdog.
6. **Fused patched Go 1.27**: embedded site handlers inside `cloudflared` with 16 KiB initial stacks and 512-stream flood backpressure (`30-min` soak: `1,170,001 reqs @ 650 req/s`, `0` err).
7. **Clean-room Rust (`rust-biscuit`)**: implemented Cloudflare Tunnel HTTP/2 + Cap'n Proto from scratch; dropped RSS `107.4 → 6.5 MiB`.
8. **Clean-room Blood (`blood-biscuit`) + `myaku-arm64`**: zero-GC Full-LTO + PGO server with primed HPACK fast paths and zero-stack SSE reactor (`3.6 MiB` RSS, `39 µs` CPU/req, `7,176 req/s` peak) + ARM64 M:N fiber runtime port.
9. **On-device `Qwen3.5-532M` (`engine/`)**: pure C11 ARMv8.0-A NEON runtime (`W4A5 + MTP-1`), `O_DIRECT` prefix snapshots (`0` major faults), `14.3 MiB` `BFIX` LZ4 eMMC encyclopedia, and live `/ai` chat studio.
10. **Pure-Blood TLS 1.3 egress gateway**: deleted the `9.8 MiB` static `curl` binary from the Echo Dot, moved all 28 external APIs (incl. Open-Meteo HTTPS and streaming YouTube) onto Blood's pooled loopback gateway (`127.0.0.1:8083`).

</details>

---

## Run Biscuit AI Locally (3 Commands)

Build the dependency-free C11 engine and run the exact model running on the Echo Dot on macOS or Linux:

```bash
make -C engine native && make -C engine test
hf download Ciphore/biscuit-qwen35-532m biscuit-qwen35-532m-v5_1-poke-q4_0-fp16dn-mtp1.bsct biscuit-facts.bfix --local-dir .
./engine/build/biscuit-llm \
  --model biscuit-qwen35-532m-v5_1-poke-q4_0-fp16dn-mtp1.bsct \
  --flash-index biscuit-facts.bfix \
  --system-prefix --max-seq 1024 --mtp-draft 1 \
  --prompt "Make the ring cyan aurora"
```

---

## Building & Testing

**C11 AI engine (`engine/`):**
```bash
make -C engine native && make -C engine test   # local build + engine/tool/parity tests (-Werror)
make -C engine aarch64                        # static Cortex-A53 musl build + 0 LSE/DOT/FP16 gate
```

**Blood production web server & TLS 1.3 egress gateway (`blood-biscuit/`):**
```bash
cd blood-biscuit
blood test      # 159 unit & loopback integration tests
./build.sh      # embeds server/static/*.html, builds static arm64 binary, verifies 0 LSE
```

**Rust comparison server (`rust-biscuit/`):**
```bash
cd rust-biscuit && cargo test && ./build.sh
```

**Regenerating precompressed UI assets (`server/static/`):**
```bash
brotli -q 11 -c server/static/index.html > server/static/index.html.br
brotli -q 11 -c server/static/ai.html > server/static/ai.html.br
```

---

## Repository Map

```text
blood-biscuit/   Live production Blood server, clean-room Cloudflare Tunnel & TLS 1.3 egress gateway
engine/          Pure C11 / ARMv8.0-A NEON LLM inference engine (biscuit-llm), BFIX flash index & tools
server/          Embedded frontend assets (index.html, ai.html) & earlier Go implementation
rust-biscuit/    Clean-room Rust Cloudflare Tunnel & site server (shootout baseline)
myaku-arm64/     Linux ARM64 port of the Myaku M:N fiber runtime + soak leak fix
training/        Distillation, QAT, BSCT exporter & evaluation suites for Qwen3.5-532M
research/        Raw A-B-C-C-B-A shootout logs, soak benchmarks & egress gateway measurements
docs/            README hero banner, live screenshots & vector architecture/benchmark diagrams
```

<sub>Device eMMC backups, SSH keys, tunnel tokens, and search API keys are gitignored and never committed.</sub>
