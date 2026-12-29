# Myaku for Linux ARM64 (`aarch64-unknown-linux-musl`)

First Linux AArch64 (`cortex-a53+crypto`, ARMv8.0-A) port of [`NathanFlurry/myaku`](https://github.com/NathanFlurry/myaku) (Blood's stackful M:N work-stealing fiber async runtime, upstream marked *"Linux x86-64 only"*).

Built and cross-compiled against upstream commit `2e8fa07052d272ab35c534f3f31ec302281c2ceb` (Blood `0.0.19` fork) on macOS ARM64 targeting static `aarch64-unknown-linux-musl`.

## Contents

- `myaku-aarch64.patch` — clean, minimal diff against `NathanFlurry/myaku` (`2e8fa070`, 15 files, 789 diff lines)
- `verify-aarch64-tls.py` — ELF64 AArch64 static verifier: checks `PT_INTERP` absence, `.note.blood.reload` version `1`, zero ARMv8.1/8.2 LSE atomic instructions, and scans `mrs xN, tpidr_el0` usage across `bl`/`blr` calls
- `selftest/` — 6-part native ARM64 fiber selftest (`10,000` fibers + FP `d8–d15` preservation, work-stealing + TLS `job_id` stability, channels, 200×30 ms concurrent timers, 32-pair `epoll` loopback TCP echo, `myaku.broadcast` + `myaku.Select`)
- `bench-server/` — HTTP/1.1 + SSE streaming benchmark server (`BLOOD_TASKS=fibers` toggles OS threads vs Myaku fibers in the same binary): `/healthz`, `/api/wait?ms=50`, `/api/live` (SSE via `myaku.broadcast` + `myaku.Select`), `/` (runtime telemetry JSON)

No large binaries are stored in `myaku-arm64/`; built binaries go to `scratch/myaku-arm64/dist/`.

## Built & Verified Artifacts

| Artifact | Size | Format | `.note.blood.reload` | LSE insns | `mrs tpidr_el0` | SHA-256 |
|---|---|---|---|---|---|---|
| `myaku-fiber-selftest-arm64` | 826,344 B (807 KB) | ELF64 LE AArch64, static, stripped | `[1]` | `0` / 177,071 | 1,519 | `b08117c49d21b7e156d23e136cf4afd04dbed2ff5303e8bc07759f101d186359` |
| `myaku-bench-server-arm64` | 880,296 B (860 KB) | ELF64 LE AArch64, static, stripped | `[1]` | `0` / 188,628 | 1,742 | `f5c7ae38377d94e5b1e58118548623010e310f1a81307e7dd4d84f9863808e72` |
| `myaku-aarch64.patch` | 789 lines | unified git diff | — | — | — | `c679c114a2acd685fd51f7978dacbb6cd2d21a176f6bbc895a681a39` |

Additional binary checks passed:
- `__clear_cache` linked from `libclang_rt.builtins-aarch64.a` (`dc cvau, x10` = `0xd50b7b2a`, `ic ivau, x9` = `0xd50b7529` present in both binaries)
- `@__blood_rt_root + 456` (`ROOT_ULOCK_FP` = `.data + 0x208`) populated with live `@blood_rt_task_words` function pointer (`0x2242b0` in selftest, `0x226470` in bench-server)
- `verify-aarch64-tls.py --tls-check` findings: 1 warning in selftest (`0x2947f8`) and 3 in bench-server (`0x226068`, `0x2260c4`, `0x299d78`), manually inspected and verified benign:
  - `0x2947f8` / `0x299d78`: `det_sched_slot` (`@__blood_tls_tid` fallback only when `det_sched_slot() == 0`, i.e., outside a fiber; `x20` is a heap pointer)
  - `0x226068` / `0x2260c4`: `@__blood_export_unwind` clearing `@__blood_dead_head` / `@__blood_clone_head` right after `free(ptr)`, which cannot switch stacks

## x86-64 → AArch64 ABI & Runtime Changes

| File | Change |
|---|---|
| `compiler/llvm/runtime/tls_addr.blood` | Added `TLS_ADDR_FRESH_AARCH64` using `adrp`/`ldr :gottprel:` + `mrs x16, tpidr_el0` + `add` (`"=r,S,~{x16}"`); enabled `tls_addr_fresh` for `LlvmTarget.Aarch64Linux`. Static `ld.lld` relaxes GOTTPREL loads to `movz`/`movk` + `mrs x16, TPIDR_EL0` + `add`. |
| `compiler/llvm/runtime/task_words.blood` | Enabled `has_task_words` for `LlvmTarget.Aarch64Linux` (`@blood_rt_task_words` IR is already target-independent). |
| `compiler/llvm/runtime/export_frame.blood` | Enabled `has_task_catch` for `LlvmTarget.Aarch64Linux` (`EMBED_JMP_BUF_TY` `[64 x i64]` = 512 B exceeds AArch64 musl `jmp_buf` = 22×8 = 176 B). |
| `compiler/link/stamp.blood` | No edit needed; automatically emits `.note.blood.reload` version `1` whenever `tls_addr_fresh` is `true`. |
| `std/rt/fiber.blood` | Added `fiber_is_aarch64()`; enabled `.Aarch64` in `fiber_supported_ask()`; cached `TLS_HOST_CPU = 2` (AArch64) instead of hardcoded `1` (x86-64) in `fiber_supported_ask`, `fiber_sched_adopt`, and `fiber_watch_entry` (critical — `1` would route every `futex`/`epoll`/`stat` call to x86-64 layouts/syscalls). Widened `fiber_id` / `fiber_id_block` / `fiber_join_id` from `(35-bit page, 27-bit gen)` (47-bit x86-64 VA) to **`(36-bit page, 26-bit gen)`** (`0xF_FFFF_FFFF`, `FIBER_GEN_MOST = 0x3FF_FFFF`) because ARM64 Linux (`VA_BITS=48`) maps user stacks with bit 47 set (`0x0000_ffff_...`). (Matching test shifts updated in `std/rt/fiber_layout_tests.blood`.) |
| `std/rt/fiber_stack.blood` | Added 164-byte AAPCS64 `fiber_switch` + `fiber_entry_stub` (`+152` / `0x98`), 176-byte 16-byte-aligned initial stack frame, and `FiberStackSys.clear_cache` (`__clear_cache`) called before `mprotect(PROT_READ|PROT_EXEC)`. |
| `std/rt/fiber_io.blood` | Fixed `struct epoll_event` layout on AArch64: **16 bytes** (`u32 events` at `+0`, 4 B pad, `u64 data` at `+8`) vs packed 12 bytes (`+4`) on x86-64; reduced per-page event batch from 256 to **192** (`192 × 16 = 3072 ≤ 3080 = EVENTS_ARM`) to fit in the existing 4,096 B `FS_EVENTS` page without overlap. |
| `std/rt/io.blood` | Fixed `SYS_PREADV2` (`327` → **`286`**) and `SYS_PWRITEV2` (`328` → **`287`**) on AArch64 (critical — `328` is invalid on AArch64 and would break fiber stdout/stderr writes). |
| `std/tasks/stats.blood` | Updated `fiber_frame_last` (`0xa0` = `160`, after `blr x20` at `0x9c`) and `fiber_dump_frames` (`x29` at `sp+80`, `x30` at `sp+88`). |
| `std/rt/fiber_cancel_tests.blood` | Fixed `gettid` (`186` → **`178`**) and `tgkill` (`234` → **`131`**) on AArch64. |
| `std/rt/{fiber*,io}.blood`, `std/sys/poll/backend.blood`, `std/tasks/stats.blood` | Added `std.os.target_os() != 0u8` (constant-folded away on Linux) guards so Blood's intra-procedural `prune.blood` builds the macOS ARM64 cross-compiler cleanly without tripping on `@target(os = "linux")` foreign symbols (including inside the `stream_write_helped` closure). |
| `tools/fork/build.sh` | Re-sign `blood.new` with `codesign -s - -f` after `strip` on Darwin so macOS ARM64 does not SIGKILL the stripped binary. |

Verified Linux AArch64 musl constants (against Alpine `aarch64` sysroot headers):
- `SYS_futex = 98`, `SYS_sched_yield = 124`, `SYS_tgkill = 131`, `SYS_rt_sigprocmask = 135`, `SYS_gettid = 178`, `SYS_preadv2 = 286`, `SYS_pwritev2 = 287`, `SYS_epoll_pwait2 = 441`
- `EPOLL_CLOEXEC = 0x80000`, `EFD_CLOEXEC | EFD_NONBLOCK = 0x80800`, `ECANCELED = 125`
- `MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE = 0x4022`, `MAP_STACK = 0x20000`, `MADV_DONTNEED = 4`, `MADV_GUARD_INSTALL = 102` (gracefully falls back to `mprotect(..., 0)` on kernels < 6.13)
- `struct sigaction` (musl): `sa_handler` at `+0`, `sa_mask` (128 B) at `+8`, `sa_flags` at `+136` (`SA_SIGINFO=4`, `SA_ONSTACK=0x08000000`, `SA_RESTART=0x10000000`), `sa_restorer` at `+144`; `siginfo_t.si_addr` at `+16`
- `jmp_buf`: `unsigned long[22]` = 176 bytes (fits inside `EMBED_JMP_BUF_TY = [64 x i64]` = 512 bytes)

## AAPCS64 Context Switch (`std/rt/fiber_stack.blood`)

```asm
fiber_switch:                     ; x0 = &save_sp (pointer), x1 = new_sp (value, NOT pointer)
    sub  sp, sp, #176             ; 16-byte aligned (11 * 16)
    stp  x19, x20, [sp, #0]
    stp  x21, x22, [sp, #16]
    stp  x23, x24, [sp, #32]
    stp  x25, x26, [sp, #48]
    stp  x27, x28, [sp, #64]
    stp  x29, x30, [sp, #80]
    stp  d8,  d9,  [sp, #96]
    stp  d10, d11, [sp, #112]
    stp  d12, d13, [sp, #128]
    stp  d14, d15, [sp, #144]
    mrs  x9,  fpcr
    mrs  x10, fpsr
    stp  x9,  x10, [sp, #160]
    mov  x9,  sp
    str  x9,  [x0]                ; *save_sp = old_sp
    mov  sp,  x1                  ; sp = new_sp (direct move, matching x86-64 `mov rsp, rsi`)
    ldp  x9,  x10, [sp, #160]
    mrs  x11, fpcr
    cmp  x9,  x11
    b.eq 1f                       ; skip msr fpcr if unchanged (avoids Cortex-A53 stall)
    msr  fpcr, x9
1:  mrs  x11, fpsr
    cmp  x10, x11
    b.eq 2f
    msr  fpsr, x10
2:  ldp  d14, d15, [sp, #144]
    ldp  d12, d13, [sp, #128]
    ldp  d10, d11, [sp, #112]
    ldp  d8,  d9,  [sp, #96]
    ldp  x29, x30, [sp, #80]
    ldp  x27, x28, [sp, #64]
    ldp  x25, x26, [sp, #48]
    ldp  x23, x24, [sp, #32]
    ldp  x21, x22, [sp, #16]
    ldp  x19, x20, [sp, #0]
    add  sp, sp, #176
    ret

fiber_entry_stub:                 ; offset +152 (0x98)
    mov  x0, x19                  ; f
    blr  x20                      ; main(f), return address = code_page + 160 (0xa0)
    brk  #0                       ; trap if main ever returns
```

Initial frame at `sp = top - 176` (all 22 `u64` words zeroed first): `sp+0` = `f` (`x19`), `sp+8` = `main` (`x20`), `sp+80` = `0` (`x29` fp), `sp+88` = `FS_CODE + 152` (`x30` lr). After `add sp, sp, #176; ret`, `sp == top` (16-byte aligned because `FIBER_BLOCK = 1536` is a multiple of 16).

## Investigation of Upstream's +11% Two-Hour Soak Leak

Upstream `DETAILS.md` notes *"Memory grows slowly under long, steady load. In a two-hour soak test, resident memory grew about 11% and had not levelled off."* Inspecting `std/rt/fiber_stack.blood`, `std/rt/fiber.blood`, `std/rt/fiber_io.blood`, and `std/sys/poll/task_queue.blood` reveals four concrete retention paths (documented here without altering fragile pool locking semantics):

1. **Sticky `NAMED_FOR_GOOD` pins (`fiber_stack.blood:359-366, 922`, `task_queue.blood:121`):** Calling `fiber_stack_pin()` permanently ORs `0x8000_0000` into `FB_NAMES`, which is never cleared when a stack is reused. In `fiber_pool_shrink()`, pinned stacks are never unmapped — their 4 KiB top page and 2 kernel VMAs stay live forever, and they are re-inserted at `SP_NEW` with a fresh timestamp `now`.
2. **Monotonic ring advancement on non-empty pools (`fiber_stack.blood:855-862, 922`):** `fiber_pool_set()` resets `SP_OLD`/`SP_NEW` back to `0` *only* when `old == new` (pool completely empty). Under steady load where at least one idle or pinned stack stays in the pool, `fiber_pool_shrink()` pops aged pinned stacks from `SP_OLD` and re-pushes them at `SP_NEW`, steadily faulting more pages of the 16 MiB `FIBER_RING` per class (up to 64 MiB virtual/resident across 4 classes).
3. **Retired stacks (`fiber.blood:2058`):** Tasks that trap (`FB_TRAPPED != 0`) or reach `FIBER_GEN_MOST` (`0x7FF_FFFF`) call `fiber_stack_retire()` and remain mapped permanently.
4. **Unfreed fd/waiter structures (`fiber_io.blood`):** `ROOT_FIBER_FDS` (256 KiB directory + 4 MiB chunks) and `FG_PLACES` (`fiber_fd_place`, 16 B per extra concurrent waiter on a single fd) grow monotonically to historical peak and are never unmapped.

(Also note: `demo/webserver/main.blood` itself pushes every client handle into an unpruned `Vec<Task>` — our `bench-server/` avoids that by using `std.tasks.TaskSet` with `keep_results: false`.)

## Reproducing the Build

```sh
# 1. Clone upstream Myaku and apply patch
git clone https://github.com/NathanFlurry/myaku.git scratch/myaku-arm64/src
git -C scratch/myaku-arm64/src checkout 2e8fa07052d272ab35c534f3f31ec302281c2ceb
git -C scratch/myaku-arm64/src apply "$PWD/myaku-arm64/myaku-aarch64.patch"

# 2. Build compiler + sealed std-store on macOS ARM64 using Blood 0.0.19 seed
env SEED="$PWD/scratch/myaku-arm64/seed-0.0.19/blood" CHECK=0 KEEP=1 \
    scratch/myaku-arm64/src/tools/fork/build.sh "$PWD/scratch/myaku-arm64/out"

# 3. Cross-compile ARM64 static musl binaries (Cortex-A53 + crypto, zero LSE)
MYAKU="$PWD/scratch/myaku-arm64/out/blood"
SYSROOT="$PWD/scratch/blood-probe/musl-sysroot"
CC="$PWD/scratch/blood-probe/aarch64-unknown-linux-musl-clang"
cd scratch/myaku-arm64/apps
env BLOOD_CPU=cortex-a53+crypto BLOOD_MUSL_SYSROOT="$SYSROOT" BLOOD_CC="$CC" \
    "$MYAKU" build --release --target aarch64-unknown-linux-musl selftest.main \
    -o "$PWD/../dist/myaku-fiber-selftest-arm64"
env BLOOD_CPU=cortex-a53+crypto BLOOD_MUSL_SYSROOT="$SYSROOT" BLOOD_CC="$CC" \
    "$MYAKU" build --release --target aarch64-unknown-linux-musl bench_server.main \
    -o "$PWD/../dist/myaku-bench-server-arm64"

# 4. Verify ELF format, .note.blood.reload, zero LSE, and TLS reloads
python3 myaku-arm64/verify-aarch64-tls.py --tls-check \
    scratch/myaku-arm64/dist/myaku-fiber-selftest-arm64 \
    scratch/myaku-arm64/dist/myaku-bench-server-arm64
```

## Live Echo Dot (Cortex-A53) Verification & 5-Way Shootout

Verified live on the 2016 Echo Dot (4× Cortex-A53 @ 1.50 GHz, 512 MiB RAM, mainline `aarch64` Linux `7.0.0-rc6`, `0` LSE). Source of truth: [`research/shootout-20261229-myaku-arm64/results.txt`](../research/shootout-20261229-myaku-arm64/results.txt) & [`results-1000c.txt`](../research/shootout-20261229-myaku-arm64/results-1000c.txt).

### Native Selftest (`myaku-fiber-selftest-arm64`)

| Configuration | Result | Key Metrics |
|---|---|---|
| `BLOOD_FIBER_WORKERS=4` | **6/6 PASS** | **10,000 stackful fibers in `20 ms`** (`500k` fibers/s), `fp_bad=0`, `job_id_bad=0`, `31,428` switches, `14,454` cross-core steals, `32/32` epoll TCP pairs, `200×30 ms` timers in `32 ms` |
| `BLOOD_FIBER_WORKERS=4 BLOOD_FIBER_MIGRATE=1 BLOOD_TASKS_CHECK=1` | **6/6 PASS** | `33,016` switches, `22,102` cross-core steals, `0` TLS/FP faults |

### 5-Way Concurrency Shootout — 500 Clients (`results.txt`)

| Runtime | SSE Spectators (6 s @ 1 Hz) | SSE RSS (Delta / conn) | Threads | `/api/wait?ms=50` (8 s) | Wait RSS |
|---|---|---:|---:|---:|---:|
| **Stock Blood** (OS threads, same binary) | `251 / 500` stalled (`8.01 s`) | `29.19 MiB` | `255` | `1,935.3 req/s` (`247 err`, `467.4 ms` p99) | `29.32 MiB` |
| **Myaku-ARM64** (same binary + `BLOOD_TASKS=fibers`) | **`500 / 500`** (`0.46 s`, `3,000/3,000`) | `8.00 MiB` (`+14.3 KB`) | `5` | **`2,207.1 req/s`** (`0 err`, **`327.4 ms` p99**) | `12.02 MiB` |
| **Go 1.27** (goroutines) | `500 / 500` (`0.46 s`, `86.3 ms` fanout p99) | `19.74 MiB` (`+30.5 KB`) | `9` | `2,205.9 req/s` (`0 err`, `374.3 ms` p99) | `26.52 MiB` |
| **Rust / Tokio** (stackless async) | `500 / 500` (`0.44 s`, `85.6 ms` fanout p99) | `3.00 MiB` (`+5.0 KB`) | `5` | `2,210.7 req/s` (`0 err`, `370.1 ms` p99) | `3.00 MiB` |
| **Blood v4.2** (zero-stack epoll, live prod `:8081`)* | **`500 / 500`** (`0.46 s`, `2,500/2,500`) | **`4.41 → 5.45 MiB` (`+2.14 KB`)** | `12` (`+0`) | `5,789.8 req/s` `/healthz` (`0.0421 ms/req`, `0 err`) | `4.41 MiB` |

*\*Live production server with 4 active Cloudflare H2 TLS tunnels serving full 1.4 KB Pulse JSON SSE payloads at 0.5 Hz (`+2.14 KB`/spectator — smallest delta of all 5 architectures). Myaku-ARM64 recorded `65,421` switches and `12,097` steals during the 500c wait run.*

### 5-Way Concurrency Shootout — 1,000 Clients (`results-1000c.txt`)

| Runtime | SSE Spectators (5 s @ 1 Hz) | SSE RSS | Threads | `/api/wait?ms=200` (8 s) | Wait RSS |
|---|---|---:|---:|---:|---:|
| **Stock Blood** (OS threads, same binary) | `251 / 1,000` stalled (`8.01 s`) | `29.53 MiB` | `255` | `901.6 req/s` (`749 err`, `598.9 ms` p99) | `29.58 MiB` |
| **Myaku-ARM64** (same binary + `BLOOD_TASKS=fibers`) | **`1,000 / 1,000`** (`1.00 s`, `0` EOF) | **`13.45 MiB`** | `5` | **`1,910.4 req/s`** (`0 err`, `858.8 ms` p99) | **`19.11 MiB` (`2.5×` < Go)** |
| **Go 1.27** (goroutines) | `1,000 / 1,000` (`1.00 s`, `0` EOF) | `32.66 MiB` | `8` | `2,098.7 req/s` (`0 err`, `762.2 ms` p99) | `48.25 MiB` |
| **Rust / Tokio** (stackless async) | `1,000 / 1,000` (`1.11 s`, `0` EOF) | `5.43 MiB` | `5` | `2,073.6 req/s` (`0 err`, `687.9 ms` p99) | `5.43 MiB` |

## Running on Echo Dot (ARM64 Linux)

```sh
# 1. Run native fiber selftest (expect MYAKU_ARM64_SELFTEST=PASS)
BLOOD_TASKS=fibers BLOOD_FIBER_WORKERS=4 ./myaku-fiber-selftest-arm64
# Optional forced-migration stress test:
BLOOD_TASKS=fibers BLOOD_FIBER_WORKERS=4 BLOOD_FIBER_MIGRATE=1 ./myaku-fiber-selftest-arm64

# 2. Start HTTP/1.1 + SSE benchmark server
BLOOD_TASKS=fibers BLOOD_FIBER_WORKERS=4 ./myaku-bench-server-arm64 8089
```

Note: `tools/fork/tls-scan/scan.py` upstream reads x86-64 disassembly only; `myaku-arm64/verify-aarch64-tls.py` provides the AArch64 basic-block `tpidr_el0` check and LSE audit.
