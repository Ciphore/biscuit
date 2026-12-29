#!/usr/bin/env python3
"""Verify an AArch64 static Linux ELF built by myaku-arm64.

Checks:
1. ELF64 little-endian AArch64 executable, no PT_INTERP (fully static).
2. .note.blood.reload ELF note present (owner="Blood\\0", type=1, version=1).
3. Zero unguarded ARMv8.2 LSE atomic instructions (safe for Cortex-A53 ARMv8.0).
4. Optional --tls-check: scans disassembly for `mrs xN, tpidr_el0` addresses
   carried live across `bl`/`blr` calls (lightweight AArch64 companion to
   tools/fork/tls-scan/scan.py).
"""
import re
import struct
import subprocess
import sys

OBJDUMP = "/opt/homebrew/opt/llvm/bin/llvm-objdump"

# ARMv8.1-A LSE atomic mnemonics (NOT supported on Cortex-A53 ARMv8.0-A).
LSE_RE = re.compile(
    r"^\s*(?:cas|casp|swp|"
    r"ldadd|ldclr|ldeor|ldset|ldsmax|ldsmin|ldumax|ldumin|"
    r"stadd|stclr|steor|stset|stsmax|stsmin|stumax|stumin)"
    r"(?:a|l|al)?(?:b|h)?\s",
    re.IGNORECASE,
)

INSN_RE = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(.*)$")
FN_RE = re.compile(r"^([0-9a-f]+) <(.+)>:$")
MRS_TPIDR_RE = re.compile(r"^mrs\s+(x\d+),\s*(?:TPIDR_EL0|tpidr_el0)$")
ADD_TP_RE = re.compile(r"^add\s+(x\d+),\s*(x\d+),\s*(x\d+|#)")
MOV_REG_RE = re.compile(r"^mov\s+(x\d+),\s*(x\d+)$")
BRANCH_CALL_RE = re.compile(r"^(?:bl|blr)\s+(.*)$")
MEM_USE_RE = re.compile(r"\[([xw]\d+)")
DST_REG_RE = re.compile(r"^(?:ldr|ldp|ldar|ldxr|add|sub|mov|movz|adrp|mrs|orr|and|eor|lsl|lsr|ubfx|sbfx|sxtw|csel|cset|mul|udiv|sdiv|msub|madd|bfm|ldrb|ldrh|ldrsw|ldrsb|ldrsh)\s+([xw]\d+)")


def check_elf_and_note(path):
    data = open(path, "rb").read()
    assert data[:4] == b"\x7fELF", "not an ELF file"
    ei_class, ei_data = data[4], data[5]
    assert ei_class == 2 and ei_data == 1, f"expected ELF64 LE, got class={ei_class} data={ei_data}"
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    assert e_machine == 183, f"expected EM_AARCH64 (183), got {e_machine}"
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    has_interp = False
    reload_versions = []
    for i in range(e_phnum):
        ph = e_phoff + i * e_phentsize
        p_type = struct.unpack_from("<I", data, ph)[0]
        p_offset = struct.unpack_from("<Q", data, ph + 8)[0]
        p_filesz = struct.unpack_from("<Q", data, ph + 32)[0]
        if p_type == 3:  # PT_INTERP
            has_interp = True
        if p_type == 4:  # PT_NOTE
            off = p_offset
            end = p_offset + p_filesz
            while off + 12 <= end:
                namesz, descsz, ntype = struct.unpack_from("<III", data, off)
                name = data[off + 12 : off + 12 + namesz]
                desc_off = off + 12 + ((namesz + 3) & ~3)
                if name == b"Blood\x00" and ntype == 1 and descsz == 4:
                    ver = struct.unpack_from("<I", data, desc_off)[0]
                    reload_versions.append(ver)
                off = desc_off + ((descsz + 3) & ~3)
    return e_type, has_interp, reload_versions, len(data)


def norm_reg(r):
    if r.startswith("w"):
        return "x" + r[1:]
    return r


def scan_disasm(path, check_tls=False):
    proc = subprocess.Popen(
        [OBJDUMP, "-d", path],
        stdout=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    fn = ""
    lse_hits = []
    tpidr_count = 0
    total_insns = 0
    # Conservative single-basic-block linear check for kept TP-derived regs across bl/blr.
    # (Resets on branches/labels to avoid false positives; catches direct cached-TLS-across-call.)
    tp_regs = set()
    kept_regs = set()
    tls_warnings = []

    for line in proc.stdout:
        m = FN_RE.match(line.rstrip("\n"))
        if m:
            fn = m.group(2)
            tp_regs.clear()
            kept_regs.clear()
            continue
        im = INSN_RE.match(line)
        if not im:
            continue
        addr, _word, insn = im.groups()
        total_insns += 1
        # Strip trailing comment `// ...`
        clean = insn.split("//", 1)[0].strip()
        if LSE_RE.match(clean):
            lse_hits.append((fn, addr, clean))
        if not check_tls:
            continue
        m_tp = MRS_TPIDR_RE.match(clean)
        if m_tp:
            tpidr_count += 1
            r = m_tp.group(1)
            tp_regs.add(r)
            kept_regs.discard(r)
            continue
        if clean.startswith(("b ", "b.", "cbz ", "cbnz ", "tbz ", "tbnz ", "br ", "ret")):
            tp_regs.clear()
            kept_regs.clear()
            continue
        m_call = BRANCH_CALL_RE.match(clean)
        if m_call:
            target = m_call.group(1)
            # Only callee-saved GPRs (x19..x28) survive calls in AAPCS64.
            kept_regs = {r for r in (tp_regs | kept_regs) if r in {f"x{k}" for k in range(19, 29)}}
            tp_regs.clear()
            continue
        # Flag dereference of a kept TP-derived register.
        for mr in MEM_USE_RE.finditer(clean):
            r = norm_reg(mr.group(1))
            if r in kept_regs:
                tls_warnings.append((fn, addr, r, clean))
        # Track simple propagation and overwrites.
        m_add = ADD_TP_RE.match(clean)
        if m_add:
            dst, s1, s2 = m_add.groups()
            if s1 in tp_regs or s2 in tp_regs:
                tp_regs.add(dst)
                kept_regs.discard(dst)
                continue
            elif s1 in kept_regs or s2 in kept_regs:
                kept_regs.add(dst)
                continue
        m_mov = MOV_REG_RE.match(clean)
        if m_mov:
            dst, src = m_mov.groups()
            if src in tp_regs:
                tp_regs.add(dst)
                kept_regs.discard(dst)
            elif src in kept_regs:
                kept_regs.add(dst)
                tp_regs.discard(dst)
            else:
                tp_regs.discard(dst)
                kept_regs.discard(dst)
            continue
        m_dst = DST_REG_RE.match(clean)
        if m_dst:
            dst = norm_reg(m_dst.group(1))
            tp_regs.discard(dst)
            kept_regs.discard(dst)

    proc.wait()
    assert proc.returncode == 0, f"llvm-objdump failed ({proc.returncode})"
    return total_insns, lse_hits, tpidr_count, tls_warnings


def main():
    args = sys.argv[1:]
    check_tls = "--tls-check" in args
    paths = [a for a in args if not a.startswith("-")]
    if not paths:
        print("usage: verify-aarch64-tls.py [--tls-check] <elf>...", file=sys.stderr)
        sys.exit(2)
    failed = False
    for p in paths:
        e_type, has_interp, versions, size = check_elf_and_note(p)
        insns, lse, tpidr_n, warns = scan_disasm(p, check_tls=check_tls)
        print(f"=== {p} ===")
        print(f"  bytes={size} elf_type={e_type} static={not has_interp} reload_note={versions}")
        print(f"  instructions={insns} lse_instructions={len(lse)} mrs_tpidr_el0={tpidr_n}")
        if has_interp:
            print("  ERROR: binary is dynamically linked (PT_INTERP present)")
            failed = True
        if 1 not in versions:
            print("  ERROR: missing .note.blood.reload version 1")
            failed = True
        if lse:
            print(f"  ERROR: found {len(lse)} LSE instructions (showing up to 10):")
            for fn, addr, insn in lse[:10]:
                print(f"    {fn} @ {addr}: {insn}")
            failed = True
        if check_tls and warns:
            print(f"  TLS_WARNINGS={len(warns)} (showing up to 10):")
            for fn, addr, r, insn in warns[:10]:
                print(f"    {fn} @ {addr} [{r}]: {insn}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
