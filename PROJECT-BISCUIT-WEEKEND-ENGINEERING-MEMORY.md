# Project Biscuit: a weekend of constraint engineering on a 2016 Echo Dot

**Audience:** future coding agents first, technically minded humans second  
**Provenance:** written by the SWE-2.1 agent on 2026-12-07 as a persistent engineering memory  
**Scope:** the December 2026 Project Biscuit web-serving, kernel, transport, overload and crowd-scaling experiments  
**Status:** a factual memory, not a press release; unresolved and unproven items are labeled as such

---

## Executive summary

Over one weekend, Project Biscuit turned a 2016 Amazon Echo Dot 2 into a public, interactive web server. Not a static demo proxied through a powerful machine: the actual speaker terminates the tunnel traffic, serves the application, tracks visitors, exposes live telemetry and lets people control its physical light ring.

The device is deeply unsuitable for this job:

- four Cortex-A53 cores;
- 512 MiB of RAM;
- consumer Wi-Fi as the production network path;
- a small eMMC device;
- a thermally constrained plastic enclosure;
- a tunnel connector whose upstream defaults assume much larger hosts.

By the end of the weekend it had:

- moved the production service from the old ARMv7 environment onto a mainline-based aarch64 Linux 7.0-rc6 kernel;
- measured a **31% same-kernel public-throughput improvement** from native arm64 services;
- reduced the measured small-request cost to about **0.531 CPU-ms/request** in the best sustained public validation;
- sustained about **3.70k public `/healthz` requests/s for 60 seconds** in a controlled test;
- survived an intentionally excessive open-loop flood after fixing an unbounded HTTP/2 stream-memory failure;
- exposed and fixed a real crowd-scaling bug in visitor presence accounting;
- produced a preserved local harness for the next architectural experiment: dispatching site handlers inside the tunnel connector rather than proxying to a second process.

The point is not that an Echo Dot is good infrastructure. It is not. The point is that constraint engineering is transferable: measure the actual bottleneck, remove work before adding capacity, treat negative results as evidence, and never confuse a benchmark target with the rate actually achieved.

---

## 1. Why this document exists

This is written as a memory for future agents because Project Biscuit has too much scattered experimental state to reconstruct reliably from terminal history alone. It is also written so a human engineer can read it without needing to know which agent typed which command.

The collaboration had three roles:

- **the owner** set the direction, accepted risk, made product and design judgments, and decided which tradeoffs were acceptable;
- **SWE-2.1** performed most of the implementation, measurement, deployment and recovery work described here;
- **Codex** later performed a second-agent architectural review, built the mixed-traffic connector laboratory, and correctly redirected attention toward real-crowd behavior rather than `/healthz` hero numbers.

The owner is an economist by training. That turned out to be an advantage rather than something to hide. The useful habit was economic in the best sense: every optimization was treated as a marginal-cost claim. What work are we removing? What constraint are we relaxing? What is the measured benefit after noise, and what do we give up?

That framing is more credible than pretending this was a conventional engineering plan. It was not. It was iterative systems archaeology on a device that was never supposed to be a server.

---

## 2. The starting point

Project Biscuit already had the difficult device-enablement context: Echo Dot 2 hardware, codename `biscuit`, MediaTek MT8163, an unlockable boot path, postmarketOS-derived mainline kernel work, owner-imported wireless firmware, and a way to control the light ring.

The weekend question was narrower and stranger:

> Can this physical object carry a real public website in a way that is fast, interactive, measurable and recoverable?

The initial production shape was approximately:

```text
browser
  ↓ HTTPS
Cloudflare edge
  ↓ encrypted tunnel
cloudflared on the Echo
  ↓ Unix socket
echod on the Echo
  ↓
Go handlers, visitor state, telemetry, ring control
```

The first bottleneck was not compute in the abstract. It was the shape of the workload. A page that looks simple can still generate a continuous tax:

- initial HTML;
- a visit beacon;
- presence heartbeats;
- live telemetry polling;
- occasional deep telemetry;
- ring reads and writes;
- all of it multiplied by every open browser.

So the first correct optimization was not “make the CPU faster.” It was **make repetitive work stop reaching the Echo**.

---

## 3. Act I: reduce the work before optimizing the worker

### 3.1 Edge-cache the shell

The largest cheap win was Cloudflare edge caching. Once the HTML shell became cacheable, Cloudflare could absorb most repetitive page loads. In one validation, the edge served roughly **1,657 public HTML requests/s** while only **14 origin tunnel requests** reached the Echo during a six-second benchmark.

That number should not be read as “the Echo can serve 1,657 pages/s.” It means the opposite: the architecture works because the Echo usually does **not** serve the shell.

This distinction matters. Human refresh storms are survivable only because repetitive static content is offloaded. Dynamic requests are much more expensive.

The canonical-hostname migration made the same point in a less comfortable way. `echo.viewport.cc` already had a cache rule, but `biscuit.ciphore.com` initially returned `cf-cache-status: DYNAMIC` even with correct origin cache headers because Cloudflare does not cache HTML by default. An extension-based workaround did force caching, but Cloudflare's default browser TTL rewrote the downstream object to four hours—unacceptable for live telemetry. That workaround was fully reverted.

The correct solution was an explicit cache rule in the `ciphore.com` zone that made the shell and public pulse eligible while respecting the short origin TTLs. Codex made that Cloudflare-side change. Afterward, the legacy hostname edge-redirected to biscuit, biscuit HTML cache-hit normally, and `/api/pulse-public` cycled through short-lived `HIT`/`EXPIRED` states. A controlled 128-client homepage benchmark then produced **1,375.1 requests/s for 20 seconds with zero errors**. That is an edge-offload measurement, not an origin CPU benchmark.

The uncached comparison was brutal: at 128 clients, the biscuit homepage managed only about **112 requests/s** at roughly **1.42 CPU-ms/request**, because every response carried the compressed shell through the tunnel. Few results from the weekend make the architectural point more clearly.

### 3.2 Make browser polling adaptive

The frontend learned to back off as the crowd grows:

| Active visitors | Pulse interval | Presence ping interval |
|---:|---:|---:|
| normal | about 3s | about 28s |
| 25+ | about 6s | about 35s |
| 100+ | about 10s | about 45s |
| 500+ | about 15s | about 60s |

Both schedules include jitter. This avoids accidental synchronization, where hundreds of browsers all wake up in the same instant.

The initial visit beacon also returns the first pulse payload instead of returning an empty acknowledgement. That removed one bootstrap round trip per page load. Deep telemetry became demand-aware: the server does not continuously scan expensive details when nobody is looking.

### 3.3 Shrink the payload, but not blindly

The public pulse was reduced to the fields the interface actually uses. Later it gained compact CPU/GPU/SOC temperature and storage summaries, but at a cost of only about **81 bytes raw / 15 bytes gzipped** compared with the older baseline, partly because unused fields were removed.

This is the kind of trade engineers should be comfortable with: a slightly larger payload can be worth it if it prevents a much more expensive endpoint from being polled.

### 3.4 Remove the process table

The visitor-facing process table looked interesting, but it was noise for normal users and required scanning `/proc`. The correct fix was not to hide the table in the browser. The correct fix was to remove the scan and stop exposing process names, PIDs and memory details publicly.

That is a small example of a repeated principle: **do not pay for data merely because it is technically available**.

---

## 4. Act II: the mainline aarch64 migration

### 4.1 The silicon was better than the old operating mode

The old production path was 32-bit ARMv7. During the mainline investigation, an aarch64 Linux 7.0-rc6 kernel reached userspace and exposed CPU features including:

```text
fp asimd evtstrm aes pmull sha1 sha2 crc32
```

That was important evidence. The silicon had ARMv8 cryptographic instructions that the old 32-bit environment could not use. This did not by itself prove a performance win, so the next step was a controlled same-kernel comparison.

### 4.2 Native arm64 produced a real improvement

Native arm64 builds of `echod` and `cloudflared` were benchmarked against the optimized ARMv7 pair:

```text
optimized ARMv7:  about 1,630 public /healthz requests/s
native arm64:     about 2,143 public /healthz requests/s
improvement:      about 31%
```

This was a controlled same-kernel comparison, not a comparison between two random good runs. It justified continuing the migration. It still should not be interpreted as proof that ARMv8 crypto alone caused exactly 31%; the architecture change altered more than one variable.

### 4.3 The migration was a systems problem, not a kernel download

Getting the kernel to boot was only the beginning. Production needed:

- MediaTek CONSYS firmware initialization;
- Wi-Fi firmware download;
- association and DHCP;
- persistent unattended boot;
- USB rescue access;
- correct clock restoration;
- native arm64 service binaries;
- Cloudflare tunnel recovery;
- physical ring control;
- physical volume buttons.

Several failure modes were methodological rather than technical. Some early “dead kernel” results were later found to be artifacts of the boot-test harness: the device was not necessarily booting the experimental recovery image at all. That is the sort of negative result that deserves to be written down. Bad experimental plumbing can look like bad hardware.

### 4.4 Ring and buttons had ABI details

The mainline kernel exposes the IS31FL3236A ring as thirty-six LED-class PWM channels. Production uses direct userspace I²C writes, mapping the old frame format onto those channels. The channel order is not trivial: segment 11 wraps to outputs 1-3 after segments 0-10 use outputs 4-36.

The volume buttons exposed a subtler ABI problem: input events are 24 bytes on aarch64 but 16 bytes in the ARMv7 layout the server originally assumed. The parser now understands both layouts.

These are not glamorous details, but they are the difference between a kernel that boots and a device that remains physically interactive.

### 4.5 Cold boot became part of the experiment

A true no-buttons power-cycle eventually validated the production path: Wi-Fi, DHCP, native services, four tunnel connections, public health and the persisted ring state all returned without fastboot or SSH intervention.

That mattered because a server that requires a laptop and a rescue cable after every power cycle is not a server. It is a demo with a recovery ritual.

Clock behavior was part of the same lesson. The battery-less RTC had persisted shutdown time, leaving the system about seventeen minutes behind UTC after one power-off interval and confusing cache validation. Bootstrap now performs one bounded multi-peer NTP step after DHCP and before cloudflared startup.

---

## 5. Act III: attack the transport path

### 5.1 HTTP/2 beat QUIC here, but not as a universal law

On this device, HTTP/2 tunnel transport beat QUIC/PQC in measured CPU cost. Retesting on aarch64 still showed QUIC as clearly worse in that environment. That is a device- and cloudflared-specific result, not a claim that HTTP/2 is generally superior to QUIC.

The correct production rule is narrower:

> Do not change the tunnel transport away from HTTP/2 on biscuit without fresh measurement.

### 5.2 Disabled logging was still costing CPU

Profiling exposed an embarrassing upstream cost: debug request/response logging was being serialized even though the configured log level meant it would be discarded. The first patch applied the logger level correctly and guarded the serialization work. The immediate effect was about a 10% connector CPU-per-request improvement in matched runs, with public throughput moving from roughly 1.50k to 1.62-1.64k small requests/s at that stage.

This is why profiling beats intuition. The hot path was not where a quick code read suggested.

### 5.3 Header serialization was a real cost

Cloudflare's tunnel protocol serializes origin response headers into metadata. The stock path performed unnecessary map construction, canonicalization and allocation. The custom connector progressively optimized that path:

- lazy request-log construction;
- lower-allocation request cloning;
- filtering unused browser/Cloudflare metadata before origin forwarding;
- one-pass response-header serialization;
- use of already-canonical keys;
- precomputed raw-base64 response header names;
- direct assignment instead of mutation-heavy helpers.

One subtle correctness bug came from precomputing padded base64 constants. Cloudflared's serialization uses `base64.RawStdEncoding`—no padding. The padded optimization caused immediate public 502s. The corrected version strips padding and has a regression test.

That failure is worth remembering because it is exactly the kind of optimization that looks trivial until production says otherwise.

### 5.4 The Unix-socket fast path

The connector eventually gained a purpose-built HTTP/1.1 Unix-socket client, while `echod` gained a matching fast Unix-socket server. This removed generic transport behavior that did not serve this deployment:

- unnecessary `Date` formatting on the internal path;
- content sniffing;
- needless request-header mutation;
- repeated connection setup;
- avoidable parsing/copying.

The progression was measured in CPU-ms/request:

| Stage | Approximate total CPU cost |
|---|---:|
| earlier optimized baseline | about 1.35 CPU-ms/request |
| fastunix8-era warm runs | about 0.91-0.97 |
| fastunix11/12 era | about 0.66 |
| fastunix13 | about 0.579 |
| fastunix14 + custom Go runtime | about 0.531 |

These stages were not one perfectly controlled factorial experiment, so the table should not be treated as a single causal decomposition. It is still useful evidence of the direction and magnitude of the optimization path.

### 5.5 The strangest win: changing Go's starting stack size

Profiling showed meaningful time in goroutine stack growth and copying. The connector creates many short-lived per-request goroutines, so Go's small initial stacks were repeatedly grown.

A custom Go 1.27.4 runtime experiment raised the adaptive starting goroutine stack floor to 16 KiB. The patched-runtime validation:

```text
768 public clients
60 seconds
222,785 successful requests
3,696.7 requests/s
zero errors
cloudflared 0.405 CPU-ms/request
echod       0.126 CPU-ms/request
total       0.531 CPU-ms/request
```

The reverse-order standard-runtime comparison:

```text
3,172.8 requests/s
total about 0.587 CPU-ms/request
```

The patched runtime removed visible `runtime.newstack`/`copystack` samples from the connector profile. RSS stayed around 72 MiB and measured stack-in-use during load was only about 3 MiB, making the memory tradeoff acceptable on this device.

This is exactly the kind of optimization that should be treated with suspicion until reverse-order measurement and memory evidence support it. Here, both did.

### 5.6 fastunix15 fixed a correctness boundary

The latest connector iteration is `fastunix15`. It closes rather than pools a Unix connection after a chunked response. The reason is subtle: Go's chunked reader stops at the zero-size chunk, before trailers and the final CRLF. Reusing such a connection can corrupt the next response boundary.

The regression test now verifies that a POST after a chunked response succeeds on the first attempt. This is a good example of mixed-traffic testing catching something that `/healthz` benchmarking never would.

---

## 6. Act IV: frequency, voltage and heat

### 6.1 The hardware was not secretly rated for 1.5 GHz

The device is documented as the MT8163V/B bin, stock-rated at 1.3 GHz—not the 1.5 GHz MT8163V/A bin. That matters. Calling 1.5 GHz a “factory unlock” would have been false.

The experiment therefore moved in increments:

1. validate 1.4 GHz at 1.350 V;
2. keep 1.4 GHz as the boot-time safe ceiling;
3. add intermediate operating points;
4. test 1.5 GHz only after userspace and networking were up;
5. reject normal-voltage 1.5 GHz after throttling;
6. validate a mild undervolt instead.

The final experimental runtime point is approximately:

```text
1.5 GHz at 1.375 V
```

while the boot cap remains:

```text
1.4 GHz at 1.350 V
```

The regulator ceiling is treated as a hard constraint, not a suggestion.

### 6.2 Correctness mattered as much as temperature

The mild-undervolted 1.5 GHz configuration passed a five-minute, four-core AES-GCM/SHA256/gzip correctness stress:

```text
50,781 iterations
zero mismatches
steady 1.5 GHz
about 55.9°C immediately after completion
```

Separately, the mild-undervolted configuration passed a five-minute public soak with 817,942 successful requests, zero benchmark errors and temperatures mostly around 62.5-65.5°C under the conditions recorded then.

That does not prove years of reliability. It proves the configuration survived the specific test window. The distinction is important, especially for always-on operation.

### 6.3 Thermal limits are not failure thresholds

Configured thermal behavior is approximately:

| Zone | Passive cooling begins | Critical threshold |
|---|---:|---:|
| CPU | 68°C | 95°C |
| GPU | 80°C | 115°C |
| SOC | 80°C | 115°C |

During the intentionally extreme open-loop flood, CPU/GPU reached roughly 69.5°C and SOC roughly 75.9-76.1°C. Those values are not instant hardware damage, but they are too close to passive thermal management for comfort during sustained hostile traffic.

The right interpretation is operational, not dramatic: brief excursions are acceptable; living near passive thresholds is not a good always-on strategy.

---

## 7. Negative results were part of the result

A large fraction of the weekend's value came from rejecting plausible ideas. This table is intentionally prominent because engineers should distrust any optimization story that only reports wins.

| Experiment | Outcome |
|---|---|
| QUIC/PQC tunnel transport | worse CPU cost on this device; HTTP/2 retained |
| ChaCha-only TLS restriction | edge handshake failure; rolled back |
| second cloudflared replica | no consistent gain, cost memory/CPU |
| HA=8 | not better than HA=4 in reverse-order testing |
| HA=2 | only noise-level cheaper; not worth halving redundancy |
| h2c origin | collapsed to one connection, worse/noisier, misleading connection telemetry |
| `tcp_low_latency`, `tcp_notsent_lowat` | no meaningful benefit |
| `tcp_autocorking=0`, netdev budget/weight changes | noisy or no durable benefit |
| Wi-Fi IRQ affinity changes | no consistent benefit |
| CPU pinning of cloudflared/echod | no benefit; normal scheduler restored |
| `GOMAXPROCS=3` for cloudflared | no improvement and cost more CPU |
| `GOGC=800` | connector memory ballooned and was OOM-killed |
| `GOGC`/`GOMEMLIMIT` intermediate combinations | stable but inconsistent; not worth pressure |
| `GODEBUG=gcshrinkstackoff=1` | stack copying remained; memory-retention risk |
| BBR without fq | worse than cubic in controlled LAN tests |
| replacing wlan multiqueue root with fq | severe transmit failure requiring reboot |
| `RxBaWin=0x40` | inconsistent and slightly worse; restored |
| stronger 2.4 GHz Wi-Fi signal | slower than weaker 5 GHz path in controlled tests |
| normal-voltage 1.5 GHz | throttled and rejected |
| 256-stream connector cap | normal throughput regressed; 512 retained |
| direct public TLS termination on the Echo | warm keep-alive cheap, but cold distributed TLS cost moved onto the device |
| static-extension cache workaround | forced caching but inherited an unacceptable four-hour browser TTL; fully reverted |

The pattern is important: many optimizations that sound reasonable in general were wrong for this system. Measurement was not decoration. It was the mechanism by which the project avoided becoming a collection of folklore.

---

## 8. The memory mystery

At one point the dashboard sat around 70% memory usage even while idle. The obvious hypothesis was application memory. It was wrong.

The two main processes together had only about **34 MiB anonymous memory** at idle. The real cause was approximately **218 MiB of obsolete experiment artifacts in `/tmp`**.

On this device `/tmp` lives in the RAM-backed root filesystem, not on eMMC. Ramfs pages are unevictable. Linux cannot reclaim them under pressure, so they directly reduce `MemAvailable` even when tools make the memory look like ordinary file cache.

Measured before/after:

| Metric | Before cleanup | After cleanup |
|---|---:|---:|
| `MemAvailable` | 145,380 KiB | 335,960 KiB |
| `Unevictable` | 230,616 KiB | 40,312 KiB |
| `/tmp` | about 218 MiB | about 1 MiB |
| dashboard memory use | about 70% | about 30% |

A controlled 768-client memory validation afterward completed 69,395 successful requests in 30 seconds with zero errors. Even at the measured memory peak, about 282 MiB remained available. Memory use grew with simultaneous streams and buffers, not cumulative request count.

Operational rule:

> Large build and test artifacts belong in `/data`, never `/tmp`. On biscuit, `/tmp` consumes RAM.

---

## 9. Breaking it on purpose

The most important experiment was deliberately adversarial: attempt 5k, 10k and 15k public `/healthz` requests per second for one minute each.

### 9.1 The first run was methodologically invalid

The first open-loop client used an 8,192 in-flight safety cap. That cap saturated. As a result, all three phases actually started only about 4.1-4.2k requests/s.

That run still produced useful data:

```text
753,251 successful requests
zero non-200 responses
normal recovery in roughly 2-3 seconds
```

But it did not implement the intended 10k and 15k phases. The writeup could have ended there with a heroic number. It would have been wrong. The correct response was to say the methodology was insufficient and rerun the experiment.

### 9.2 The honest run killed the tunnel

With a larger in-flight cap, approximate started rates became:

| Target phase | Actual started rate |
|---|---:|
| 5k/s | about 4,998/s |
| 10k/s | about 9,683/s |
| 15k/s | about 14,262/s |

During the 10k phase:

- `cloudflared` peaked around **240.7 MiB RSS**;
- anonymous connector memory peaked around **238.7 MiB**;
- `MemAvailable` fell to about **13 MiB**;
- the kernel OOM-killed `cloudflared`;
- `echod` peaked around **135.8 MiB RSS** but survived;
- the tunnel did not automatically restart;
- public service stayed down until manual intervention.

This was the real worst-case answer: the system could handle impressive controlled load, but it could not recover from truly unbounded stream acceptance.

### 9.3 Root cause: unbounded HTTP/2 concurrency

Cloudflared advertised effectively unlimited HTTP/2 concurrency to Cloudflare:

```text
MaxConcurrentStreams = math.MaxInt32
```

Under flood conditions, the edge could keep opening streams faster than the device could finish them. Memory grew with active stream state. This was not a slow leak. It was unbounded concurrency-driven memory growth.

The fix was bounded backpressure:

```text
512 streams per edge connection
× 4 HA connections
= 2,048 maximum active streams
```

A tighter 256-per-connection cap was tested and rejected because normal throughput regressed to roughly 2.08-2.44k requests/s, while returning to 512 immediately produced about 3.36k/s in reverse validation.

### 9.4 The capped connector survived

Against the same severe sequence, the capped connector did not OOM. Memory still became very uncomfortable:

| Metric | Uncapped failure | Capped survivor |
|---|---:|---:|
| connector peak RSS | about 240.7 MiB | about 229.2 MiB |
| minimum `MemAvailable` | about 13 MiB | about 106 MiB |
| connector outcome | OOM-killed | survived |
| process-recovery posture afterward | no automatic restart existed | supervisor present, though the connector did not need it in this run |

Normal successful probes returned about 12 seconds after generation stopped, then settled back to ordinary latency.

This is survival, not magic. Deliberate overload still caused timeouts, edge 502s and heavy degradation. The correct next layer for truly hostile traffic is Cloudflare edge rate limiting, because local rejection still consumes tunnel and home-network work.

### 9.5 Recovery became a feature

A lightweight supervisor now checks every five seconds and restarts either public daemon if absent:

- `cloudflared`;
- `echod`.

Both restart paths were deliberately validated. This does not solve kernel hangs, but it converts the observed process-failure mode from manual recovery into automatic recovery.

### 9.6 The unexplained reboot

During Codex's later USB mixed-load testing, the Echo rebooted at approximately 08:53 UTC. The owner reported that nobody intentionally power-cycled or rebooted it. At 08:56 UTC the device had been up only about two minutes, yet both production binaries were already running again and public `/healthz` returned 200.

The automatic recovery is therefore meaningful evidence for the persistent boot path. The reboot itself is an unresolved reliability incident:

- `/sys/fs/pstore` was empty;
- no kernel crash record was found;
- the kernel log showed the MediaTek watchdog device present with a 31-second timeout, but this alone does not prove a watchdog reset or explain the reboot;
- the SSH host key changed at the same time, which is why strict host-key checking failed.

Codex handled the host-key anomaly correctly: it paused, verified that the USB and LAN interfaces presented the same new fingerprint, used a temporary pinned host-key file for the test environment and did not blindly update the project trust store. Future agents should treat this event as an open reliability question, not as a solved problem.

---

## 10. Real crowds are not `/healthz`

The Codex review correctly challenged the meaning of the headline benchmark.

`/healthz` is tiny, and synthetic benchmark clients are deliberately excluded from visitor accounting. A real crowd does different work:

- every visitor has presence state;
- browsers send heartbeats;
- telemetry consumers open panels;
- people fight over the ring;
- paths are mixed rather than uniform;
- the cost distribution changes with the number of active identities.

### 10.1 Presence expiry scaled with crowd size

The original presence path expired old visitors while handling each heartbeat. That meant every ping could walk the entire active-visitor map.

Codex reported an isolated on-device benchmark:

| Active identities | Original update | Expiry deferred to count sweep |
|---:|---:|---:|
| 100 | 15.8 µs | 5.7 µs |
| 1,000 | 111 µs | 5.7 µs |
| 10,000 | 1.05 ms | 5.8 µs |
| 25,000 | 2.55 ms | 6.2 µs |

At 25,000 active identities, one-minute heartbeats imply roughly 417 presence updates/s. At 2.55 ms each, presence expiry alone would cost about 1.06 CPU-seconds per second—more than `echod`'s configured single Go execution slot.

The current source has the intended shape: heartbeats insert/update presence, while expiry happens when the active count is computed for a snapshot. There is a regression test proving a heartbeat does not sweep the map.

The isolated **400×** figure applies only to that function, not end-to-end throughput. That caveat should remain attached wherever the number is repeated.

### 10.2 Ring intention is not ring traffic

A crowd can generate far more control intention than a shared physical ring can or should execute. The server already limits ring writes globally and per visitor. The browser now keeps only the latest pending control state and retries a busy ring once rather than blindly firing every intermediate slider position.

This is a product decision as much as a performance decision. There is only one physical ring. Perfect throughput would not make simultaneous control meaningful.

---

## 11. The integrated-connector hypothesis

The most promising remaining architectural change came from Codex's review.

Today, a dynamic public request still does this on the Echo:

```text
HTTP/2 tunnel stream
  → cloudflared HTTP/2/HPACK/TLS processing
  → serialize as HTTP/1.1
  → Unix socket write
  → echod parse
  → Go handler
  → serialize response
  → Unix socket write
  → cloudflared parse
  → HTTP/2 response
```

The custom Unix path made this cheaper, but it did not remove the redundant exchange.

### 11.1 The connector laboratory

Codex built `research/connector-lab`, a private benchmark that replaces Cloudflare's edge with a nearby authenticated HTTP/2 client over the USB link. It supports two relevant modes:

- **split:** connector logic proxies to the separate site process over the Unix socket;
- **fused:** connector logic dispatches to the same site handlers inside the connector process.

The workload is intentionally more realistic than `/healthz`:

```text
65%  presence pings
11%  arrivals
17%  public pulse reads
4.5% deep snapshots
2%   ring reads
0.5% ring writes
25,000 possible identities
```

The ring is simulated/file-backed in the laboratory. Public pulse requests intentionally hit the origin even though a CDN could satisfy many of them in production.

Reported result at 1,400 mixed requests/s:

```text
split service CPU: about 1.09 ms/request
fused service CPU: about 0.79 ms/request
```

That is about a 27.5% CPU reduction per completed mixed request, or roughly 1.38× more work per unit CPU if the result holds.

Codex's later local capacity comparison was directionally stronger: the split connector completed about **3,400-3,500 mixed requests/s**, while the in-process prototype completed about **5,500-7,000 mixed requests/s**, with zero unexpected errors in that comparison. Those are laboratory USB numbers, not public-tunnel numbers; endpoint mix, client proximity and background load all matter. A repeated 30-minute soak was still in progress when the thread ended, so it is not evidence of sustained stability.

The same thread produced two smaller negative or preliminary results: profile-guided compilation did **not** improve the in-process build, while direct USB networking outperformed the tested Wi-Fi path. The USB result is plausible but still needs a clean public-tunnel comparison.

### 11.2 Why this is promising but unproven

This is the clearest remaining payoff hypothesis because it removes serialization, parsing, socket operations and wakeups from both sides of every dynamic request.

It is not yet production evidence because it does not yet prove:

- public managed-tunnel latency;
- physical ring behavior;
- operator authentication and trusted visitor identity under the real ingress path;
- overload behavior with the stream cap;
- process/failure isolation;
- recovery semantics when connector and application share a process;
- mixed public traffic rather than USB laboratory traffic.

The tradeoff is real: fusing the application into the connector removes a process boundary. A bug that would have killed only `echod` could kill the tunnel too. The supervisor can restart the combined process, but state lifecycle and failure semantics need explicit design.

The correct next experiment is not “rewrite everything.” It is a managed-tunnel canary behind the existing recovery path.

---

## 12. What the final system looks like

The current production architecture is approximately:

```text
browser
  ↓ HTTPS
Cloudflare edge
  ├─ cached HTML shell, usually no Echo involvement
  ├─ briefly cached public pulse
  ↓ dynamic/personal/uncached traffic
encrypted HTTP/2 tunnel, 4 HA connections
  ↓
custom stream-capped cloudflared
  (fastunix15 is the local canonical build; exact live hash should be reverified)
  ↓ purpose-built HTTP/1.1 Unix-socket transport
echod
  ├─ embedded precompressed HTML
  ├─ visitor/presence accounting
  ├─ cached pulse/deep telemetry snapshots
  ├─ ring state and I²C control
  ├─ physical button input
  └─ operator endpoints
```

Notable local canonical artifacts:

| Artifact | Purpose |
|---|---|
| `server/main.go` | site server, telemetry, visitors, ring, fast Unix server |
| `server/static/index.html` | public interface and optimization timeline |
| `server/cloudflared-2026.11.2-performance.patch` | connector reproducibility patch |
| `server/go1.27.4-starting-stack16k.patch` | custom Go runtime experiment |
| `server/dist/mainline-bootstrap.sh` | persistent boot/service startup |
| `server/dist/service-supervisor.sh` | recovery-only service supervisor |
| `research/connector-lab/` | split/fused mixed-traffic architecture benchmark |
| `research/techo5-dot/backups/<device-serial>/` | boot images, kernel builders, rollback artifacts |

Current local canonical artifact fingerprints at the time of writing. Codex verified the on-device `echo-site` and `cloudflared` hashes below over the physical USB path after pinning the same SSH host-key fingerprint on both the USB and LAN interfaces:

```text
cloudflared patch md5:       3783a4787d7cf7c03f455930253b709f
cloudflared arm64 md5:       710f52c1d1df90c6248779a624af4c91
connector version string:    2026.11.2-optecho-fastunix15-streamcap512-stack16k
echo-site arm64 md5:         3a20874f5a059fe17cbdbf3f0bfba499
index.html md5:              440727f830be3ed2604e7a358e329f50
index.html.br md5:           f24a3f28c18391b657cdc8037f119671
mainline bootstrap md5:      df02842dbafd1f1e6da9aa29b531f7d5
service supervisor md5:      92e64048eb84e69e589af1294b105664
Go starting-stack patch md5: 0397d4ee60a7a090e7317220f32340c0
```

Kernel artifacts:

```text
validated mainline boot image: fdba6f6afd60494abe451c21f1358145
1.4GHz experimental image:     0c6855d24ffc232290d61d965884e990
octune1 image:                 23825e78a79b4e7bc10578862e016cf4
```

These fingerprints are for agent reproducibility. Do not publish backups, tokens, device secrets, operator keys or raw eMMC images.

---

## 13. Current bottleneck assessment

Memory is no longer the normal bottleneck. The catastrophic memory failure was specific: unbounded stream concurrency. `/tmp` artifacts were another separate accounting illusion. Both are now understood.

`echod` endpoint logic is not the primary bottleneck either. Profiling showed most cost in transport, parsing and kernel/socket work rather than visitor counters or ring logic—at least until crowd-scale presence accounting was examined.

The remaining bottleneck stack is approximately:

1. **edge cache hit rate and cache-key correctness** for static traffic;
2. **Cloudflare edge rate limiting**, which was not implemented in the work completed here and should be verified before relying on it;
3. **the 5 GHz RF path and home network**, including retransmission/placement effects;
4. **cloudflared protocol cost**: TLS, HTTP/2, HPACK, stream state and socket I/O;
5. **the redundant connector→echod HTTP exchange**, which the fused prototype may reduce;
6. **sustained thermals**, especially if traffic remains high for hours rather than minutes.

The most important public-traffic fact is simple: a human crowd refreshing the page is not the same workload as an open-loop `/healthz` flood. The cached shell should absorb much of the former. The latter is deliberately hostile and expensive no matter how good the UI looks.

---

## 14. Recommended next experiments, in order

These are the next experiments that follow from the evidence rather than from novelty.

### 1. Verify and tune edge behavior before inviting traffic

- ensure irrelevant query strings do not fragment the HTML cache key;
- add lenient edge rate limits for `/api/ping`, `/api/ring`, `/api/stats` and `/healthz`;
- keep limits generous enough for NATed human visitors;
- do not rely on the Echo to reject traffic that should never reach the home network.

### 2. Run a realistic mixed-load public canary

The connector laboratory has local evidence. It does not yet prove the production path. Measure:

- successful requests/s by endpoint;
- p50/p95/p99 latency;
- ring acknowledgement behavior;
- memory;
- clock residency;
- temperature;
- recovery after induced process failure.

### 3. Test the fused connector as a canary, not a leap

Preserve the existing two-process production path. Trial the integrated handler dispatch behind a controlled hostname or controlled time window. The acceptance test should require both better mixed-traffic CPU/latency and acceptable recovery behavior.

### 4. Measure wired-versus-wireless end-to-end

Earlier local evidence suggested USB-NCM could be dramatically faster than the tested Wi-Fi LAN path, but the comparison was not clean: the Wi-Fi test included the Mac's wireless hop. A matched public-tunnel experiment over each uplink would show how much of the difference survives end to end.

### 5. Add true unattended recovery

The hardware watchdog exists, but was not yet integrated. `kernel.panic` was also observed as 0 at one point. Service supervision handles process exits, not kernel hangs. A device intended to run unattended needs:

- carefully validated watchdog feeding;
- panic reboot behavior;
- boot health definition;
- protection against watchdog boot loops.

### 6. Thermal-aware frequency ceilings

Fixed 1.5 GHz is currently the performance choice. For always-on operation, a better policy may be:

```text
1.5 GHz while cool
step down before passive thermal intervention
restore only after meaningful hysteresis
```

This is preferable to discovering thermal behavior during a viral traffic event.

### 7. Profile-guided optimization

A representative mixed-load CPU profile could be used for a Go profile-guided connector build. Treat this as an incremental experiment, not a guaranteed win.

---

## 15. What not to claim

For credibility, these claims should not be made without new evidence:

- that the Echo can sustain 10k or 15k dynamic requests/s;
- that the 3.7k `/healthz` measurement represents real visitor throughput;
- that the fused connector doubles public throughput;
- that the 31% arm64 improvement was caused solely by AES instructions;
- that the mild-undervolted 1.5 GHz overclock is proven safe for years;
- that surviving the open-loop flood means the service stays fast under attack;
- that Reddit traffic is equivalent to an automated stress test;
- that the kernel work is upstream-ready merely because it works on this one device.

The strongest version of the story does not need those claims.

---

## 16. The actual lesson

The impressive part of Project Biscuit is not the number 3,696.7. That number will age, and it was always specific to a small response, a controlled client, a particular edge condition and one minute of time.

The durable result is the method:

1. measure before optimizing;
2. use reverse-order comparisons because networks drift;
3. distinguish target rate from actual started rate;
4. treat latency, memory, thermals and recovery as first-class results;
5. publish negative results beside positive ones;
6. prefer removing work to making work marginally cheaper;
7. distinguish human workload shape from hostile flood shape;
8. preserve rollback before touching boot, voltage or production networking;
9. admit when a benchmark is invalid;
10. make the failure mode recoverable before inviting traffic.

That is why the project is respectable even though the hardware is ridiculous.

A 2016 Echo Dot is not a good server. That is precisely why it is a good systems experiment.

---

## Appendix A: condensed measurement record

| Measurement | Result | Caveat |
|---|---:|---|
| Cached HTML edge validation | about 1,657 req/s, 14 origin requests in 6s | mostly Cloudflare, not Echo throughput |
| Canonical cached-homepage validation | 1,375.1 req/s for 20s, zero errors | edge-cache/offload measurement |
| Uncached canonical homepage comparison | about 112 req/s, 1.42 CPU-ms/request | compressed shell crossed tunnel every request |
| ARMv7 optimized comparison | about 1,630 `/healthz` req/s | same-kernel comparison context |
| Native arm64 comparison | about 2,143 `/healthz` req/s | about 31% over ARMv7 |
| fastunix12 sustained run | 2,845.9 req/s for 60s | zero errors, about 0.664 CPU-ms/request |
| fastunix13 high-concurrency run | 3,747.1 req/s for 30s | zero errors, edge/noise dependent |
| fastunix14 + stack16k sustained run | 3,696.7 req/s for 60s | zero errors, about 0.531 CPU-ms/request |
| reverse standard-runtime comparison | 3,172.8 req/s | about 0.587 CPU-ms/request |
| streamcap512 normal validation | 3,261.6 and 3,359.5 req/s | shorter runs, zero errors |
| mild-undervolt correctness stress | 50,781 iterations, zero mismatches | five-minute test only |
| mild-undervolt public soak | 817,942 successes, 2,725.1 req/s | older conditions, five minutes |
| `/tmp` memory fix | 145→336 MiB `MemAvailable` | removed unevictable artifacts |
| controlled memory test | 69,395 successes in 30s | minimum available about 282 MiB |
| first capped-client flood | 753,251 successes | actual rate only about 4.1k/s |
| uncapped true flood | connector OOM at about 240 MiB RSS | no automatic recovery then |
| capped true flood | survived, min available about 106 MiB | severe degradation, recovery about 12s |
| presence update at 25k identities | 2.55 ms → about 6.2 µs | isolated Codex function benchmark |
| fused connector laboratory | 1.09 → 0.79 CPU-ms/request | USB mixed-load prototype, not public proof |
| fused local capacity comparison | split about 3.4-3.5k/s; fused about 5.5-7k/s | USB laboratory comparison, not sustained or public proof |
| unexpected reboot during Codex load test | services recovered automatically; cause unresolved | no pstore crash record; host key changed |

---

## Appendix B: operational rules for future agents

1. Do not place large artifacts in `/tmp`; use `/data`.
2. Regenerate `index.html.br` after editing HTML before validating or deploying.
3. Do not remove the Cloudflare tunnel, token or connector.
4. Do not run crowdsourced/public stress tests from the home network without explicit owner approval and edge protection.
5. Do not treat target request rates as achieved rates; measure starts, completions and in-flight caps.
6. Do not re-enable QUIC, BBR, fq root qdisc, CPU pinning, aggressive GOGC or h2c without fresh reverse-order evidence.
7. Do not bypass regulator voltage ceilings or treat thermal critical thresholds as safe operating points.
8. Do not expose the Go pprof listener publicly.
9. Do not publish backups, tokens, operator keys or raw eMMC images.
10. Do not silently trust a changed SSH host key; ask the owner before updating `known_hosts`.

---

## Appendix C: provenance note for a public version

If this is adapted into a public blog post, keep the agent provenance. A good public framing is:

> The human owner designed the experiment, made the risk decisions and interpreted the product implications. SWE-2.1 implemented and measured much of the system. Codex later performed an independent architectural review and built the mixed-traffic connector laboratory.

That transparency makes the work more credible, not less. In 2026, using agents is not the interesting part. The interesting part is whether the operator can direct them toward careful measurement, preserve evidence, reject bad ideas and understand the system well enough to make the next decision.

---

## 17. Postscript: the missing checks were real, and the fused connector crossed the managed-tunnel boundary

This postscript matters because the first version of this memory was written before the Codex thread and the final live experiments were fully incorporated.

Codex had indeed run the missing checks. Its local thread contained the realistic mixed-traffic experiment, connector laboratory, thermal/reboot evidence, direct USB/Wi-Fi comparison and a post-reboot soak. Correcting that provenance is important: this was not a case of one agent blindly dismissing another agent's work.

### The 30-minute mixed-traffic result

The post-reboot isolated USB mixed workload completed cleanly:

- duration: exactly 1,800 seconds;
- successful responses: **1,165,321**;
- errors: **zero**;
- successful rate: about **647.4 responses/s**;
- endpoint p99: about **8-13ms**;
- frequency: constant 1.5GHz;
- maximum observed temperatures: about **52.6°C CPU / 54.5°C SOC**;
- final temperatures: about **42.7°C CPU / 43.4°C SOC**;
- minimum observed `MemAvailable`: about **290MiB**;
- ring-write limiting: **4,680** excess write intentions limited by design.

The workload was realistic rather than health-only: presence pings, visits, pulse reads, deep snapshots, ring reads and a small number of ring writes across thousands of synthetic identities. This is strong evidence that the presence-expiry fix removed the worst crowd-scaling behavior in the site process. It is still not a public managed-tunnel capacity result.

### The reboot is evidence, not a closed case

The pre-reboot thermal sequence was more nuanced than “it overheated.” The mixed workload alone had cooled into the mid-40s. Concurrent benchmark activity then drove roughly +9°C CPU/+12°C SOC in the final two minutes. The last samples were about 65.9°C CPU and 73.2°C SOC at a steady 1.5GHz. Those values are below the nominal passive trips, but the device is running an out-of-spec 1.5GHz/1.375V operating point. Thermal-electrical instability is plausible; power, watchdog and kernel causes are not excluded.

A conservative thermal-ceiling governor was therefore added. It keeps the safer 1.4GHz boot cap initially, permits 1.5GHz while cool, steps to 1.45GHz around 60°C CPU/package or 68°C SOC, steps to 1.4GHz around 64°C CPU/package or 72°C SOC, and requires sustained cooling before stepping back up. The deployed bootstrap hash is `5012a525467c046eb3b3e79107bede6b`; governor hash is `edbc887acad29fa927c474d4fa23773a`. The governor was verified running, but its hot transition and cold-boot integration still need explicit validation.

### The laboratory result became a managed-tunnel result

The earlier fused-connector laboratory result was promising but incomplete because it did not prove token-managed orchestration, real Cloudflare ingress updates, visitor identity, physical-ring behavior, metrics, shutdown flushing or rollback. Those gaps were then closed in a controlled prototype.

The prototype embeds the real Echo site handlers in the cloudflared process while retaining Cloudflare TLS, HTTP/2 edge transport, four HA connections, managed-token orchestration and the existing 512-stream cap. Fusion is gated by `ECHO_SITE_FUSED=1`. Most importantly, it is reapplied inside the orchestration update path because managed ingress arrives after startup; a startup-only mutation would have silently disappeared.

The first controlled public swap validated the architectural boundary that had not previously been proven:

- all four managed HTTP/2 tunnel connections registered;
- the remote ingress update arrived and fusion remained active;
- public `/healthz` and `/api/pulse-public` returned 200;
- `/api/ping` returned 204;
- a ring POST using the unchanged current state returned 200 and incremented the ring-change count;
- visitor presence was visible in public stats;
- Prometheus response status metrics still worked;
- graceful shutdown unregistered tunnel connections and flushed runtime state;
- rollback to the split pair succeeded.

### Same-hour fixed-rate public CPU comparison

These were 30-second open-loop `/healthz` runs from the Mac through the real public managed tunnel. They are CPU-efficiency measurements, not capacity claims.

| Offered rate | Architecture | Completed | CPU time | CPU/request | p99 |
|---:|---|---:|---:|---:|---:|
| about 1,500/s | fused | 45,001/45,001 | 18.69 CPU-s | about 0.415 CPU-ms | 661ms |
| about 1,500/s | split | 45,001/45,001 | 30.24 CPU-s | about 0.672 CPU-ms | 413ms |
| about 1,000/s | fused | 30,001/30,001 | 13.79 CPU-s | about 0.460 CPU-ms | 158ms |
| about 1,000/s | split | 30,001/30,001 | 22.03 CPU-s | about 0.734 CPU-ms | 187ms |

The consistent result is roughly **37-38% less service CPU per public request**, or about **1.6x CPU-efficiency**. That closely supports the laboratory hypothesis. It does **not** prove 1.6x public capacity, because capacity also depends on Wi-Fi, kernel work, Cloudflare edge distribution, memory, stream limits, latency and failure behavior.

The 1,500/s tail-latency ordering was noisy and should not be treated as a fused regression or a split advantage. The cleaner 1,000/s runs had p99 values of 158ms fused versus 187ms split, but this is still only weak latency evidence.

Memory is not an obvious fused win. After load, the fused process RSS was about 66.7MiB. After rollback and before new load, the split pair was about 49.5MiB combined. Those measurements are not perfectly phase-aligned, but they are enough to reject the simplistic claim that fusion automatically reduces memory.

### Reproducibility

The fused connector is no longer just an artifact in `/tmp`:

- `server/cloudflared-2026.11.2-echofusion.patch` md5 `2601a8cba1145af464a6ddba2c2d149f`;
- `server/build-fused-cloudflared.sh` md5 `1919bb3da86fe74a1251b7ce533a62ea`;
- `server/dist/cloudflared-fused-arm64` md5 `1ab3e4cb1a3b027f687d056c90a4afac`;
- the build script reproduced that exact binary hash end-to-end;
- controlled start/rollback scripts are preserved in `server/dist/`.

Production was intentionally rolled back to the split architecture after the experiment. The fused binary remains available but is not running.

### Updated interpretation

The fused connector is now the strongest evidence-backed performance direction. The next honest milestones are not “claim victory” and not “go bare metal.” They are:

1. implement fused-aware bootstrap/supervision so exactly one architecture runs;
2. decide how direct LAN/HTTPS access should work in fused mode;
3. run mixed-workload public canaries, not only `/healthz`;
4. run overload/recovery tests against the fused process;
5. measure memory under comparable phases;
6. only then consider replacing the split production architecture.

Bare metal remains unjustified by the evidence. Linux is not the main bottleneck. The measured bottlenecks were redundant HTTP serialization/proxying, Wi-Fi/kernel network cost, thermal margin and memory/failure behavior. Bare metal would require taking ownership of Wi-Fi firmware/calibration or USB networking, a network stack, TLS, recovery and thermal behavior before reaching the point where the current measurements even apply. That is a research project, not the next performance optimization.

---

## 18. Production postscript: fusion stopped being a prototype

The fused connector was then hardened and adopted as the production architecture.

The missing operational pieces were addressed directly:

- direct LAN HTTP `:8081` and HTTPS `:8443` listeners were added inside the fused process;
- `/data/local/echo-architecture` now explicitly selects `fused` or `split`;
- the service supervisor understands both modes and cannot accidentally start competing architectures;
- the operator restart path points at the fused start script rather than the split site script;
- controlled switch and rollback scripts exist on device;
- the build no longer depends on the Mac Python installation that crashed with SIGBUS during helper use;
- the reproducible build script still reproduces the exact binary hash.

The rebuilt production fused artifact is `server/dist/cloudflared-fused-arm64` md5 `c0f3cca4229ebe8ef4ecbdc33b057e60`.

Recovery was tested deliberately. A graceful termination was replaced in about five seconds. A hard kill was replaced in about one second. Public tunnel access and direct LAN access both returned after recovery.

One benchmark mistake was preserved because it is instructive: the first public mixed test forged `Cf-Connecting-IP`. Cloudflare correctly rejected every request with error code 1000/403 before the origin. That was edge security working, not a server failure. After removing the forged header, the valid mixed test completed 39,001 requests in 60 seconds with zero errors and endpoint p99 around 120-141ms. It cost about 0.464 CPU-ms/request.

A bounded high-rate `/healthz` burst then completed 29,995/29,995 requests at about 2,902/s in 10.3 seconds with zero errors. CPU cost was about 0.346 CPU-ms/request. The fused process survived and remained serving afterward. That is strong evidence for the architecture, but it was still a ten-second burst rather than a long capacity soak.

Memory is now the primary open question. Fused RSS was about 49MiB after startup, rose to about 84.6MiB after mixed load, then fell to about 78MiB. During the high-rate burst it remained roughly flat. That is acceptable for the current device state, but not yet proof of long-term memory stability.

The correct conclusion is narrower and stronger than hype:

> The fused connector is now the production architecture because it removes a real, measured layer of work and has survived initial public, mixed, recovery, direct-access and ring validation. Its remaining production risks are memory growth, long-soak behavior and the merged failure domain—not uncertainty about whether the fundamental optimization works.

The public engineering timeline was also corrected after adoption. The deployed fused binary is now `def952012fee8525c8f5033115490822`, and the rollback split-site binary is `3c678384a5c9fb0ea45bcc63043dab29`. A supervised restart completed in about two seconds, after which both public tunnel and direct LAN health returned 200.

---

## 19. Thirty-minute soak postscript: stable memory, lower allocation churn

The long mixed-traffic soak that fusion needed has now completed. It was public, managed-tunnel traffic rather than an isolated USB laboratory run.

The baseline run completed **1,170,001 successful mixed responses in exactly 1,800 seconds** at **650.0 successful responses/s** with **zero errors**. The final cumulative p99 values were about 140ms for pings and visits, 121ms for pulse reads, 147ms for deep stats and 139-141ms for ring reads. Ring writes were deliberately disabled; the duplicated `/api/ring` output rows are read-shape artifacts. Device cost was about **0.470 CPU-ms per successful mixed request**. CPU/SOC temperatures peaked around 51.4/53.8°C and the clock stayed at the 1.5GHz ceiling.

The memory result is important because it answers the largest production caveat. RSS rose during warm-up from roughly 63MiB into the high-70s/mid-80s, then oscillated rather than continuing upward. Go heap inuse/idle oscillated, goroutines stayed nearly flat, and `go_memstats_sys_bytes` plateaued. One minute after load stopped, RSS fell from about 84.9MiB to 77.1MiB. The honest interpretation is **allocator/cache retention and fragmentation, not an unbounded leak**. Longer hours-scale observation would still be useful, but the 30-minute result does not show a leak.

The first minute of that soak had poor tail latency, then later minutes normalized. Because a later fresh-process run began with normal latency, the first minute should not be treated as a clean device regression. Open-loop client warmup, edge connection establishment and queueing were not controlled tightly enough for that inference.

A CPU profile captured during the soak showed the fused process using only about **0.27 CPU cores** at 650 mixed requests/s. The remaining cost was dominated by kernel/socket syscalls, TLS/network I/O, HTTP/2 frame/header parsing, response-header serialization and Go allocation/GC. Echo-site presence logic was visible but no longer dominant. This further weakens the case for scheduler pinning or bare-metal work.

Allocation measurement was more actionable than RSS measurement. The baseline service allocated about **5.12MB/s**, roughly **7.9kB/request**. Two targeted changes were then made:

1. snapshot gzip compression now reuses a locked compressor instead of constructing a fresh gzip/flate compressor every refresh;
2. cloudflared's response-header serializer preallocation was reduced from 512 to 256 bytes after benchmarks showed typical Echo response headers still fit without regrowth.

A 10-minute post-change public mixed soak completed **390,001 successful responses in exactly 600 seconds** at **650.0 successful responses/s** with **zero errors**. Allocation rate fell to about **4.29MB/s**, roughly **6.6kB/request**, a **16.2% reduction in allocation bytes**. Service CPU was about **0.456 CPU-ms/request** in a comparable monitor window, but that apparent roughly 3% improvement is weak/noisy evidence, not a proven capacity or latency gain.

The subtle result is that RSS did **not** materially shrink. Post-change RSS still peaked around 86MiB under `GOGC=300`; the win is lower allocation churn and GC pressure, not a smaller resident footprint. Do not overclaim it.

Final current artifacts after the public timeline was updated with real soak data:

- fused production binary: `server/dist/cloudflared-fused-arm64` md5 `1f6759c3ba2e126b3e9ca15a007538df`;
- rollback split site binary: `server/dist/echo-site-arm64` md5 `402f66b9c5ba85cbd9ff1c4cf67f9292`;
- performance patch md5 `5c64af40fa78e3bece55b2662a7eb2da`;
- fusion patch md5 `35fabd6b057d3afbf7d81b88f7836bc7`;
- fused build script md5 `3197b45fa10bba2ceb7d365cdaf72da3`;
- public static HTML md5 `1ec3ffe86393b0ee131e87fcb6ea724c`;
- compressed HTML md5 `e3bcc754da087585d5e636a173566afd`.

The previous pre-memory artifacts remain on-device as `.pre-memory` backups. Public tunnel health, direct LAN health and the updated public timeline copy were validated after the final supervised restart.

The bare-metal conclusion is now stronger, not weaker: the Linux service is stable at realistic load, uses only about a quarter of one core for 650 mixed public requests/s, and has no demonstrated unbounded memory leak. Bare metal would still mean owning networking, Wi-Fi firmware/calibration or USB networking, TLS, recovery and thermal behavior before matching the current feature set. It remains a research project, not an evidence-backed performance optimization.
