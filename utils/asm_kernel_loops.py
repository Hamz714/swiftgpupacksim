#!/usr/bin/env python3
"""
Extract the pack/unpack kernel loops from the disassembly of a swiftgpupack
binary (x86-64, objdump -M intel) and summarise them.

The kernels are inlined into run_simulation; every kernel sits between two
rdtsc instructions (getticks before and after), and the following
`lock add QWORD PTR [reg+8*k]` adds the ticks to timer k (timers.h:
1 density pack, 2 density unpack, 3 gradient pack, 4 gradient unpack,
5 force pack, 6 force unpack). Inside a segment, every backward jump defines a
loop; the particle pointer is the register advanced by the particle stride
(--stride, 160 for aos/upstream).

For each kernel and loop: number of instructions, loads, stores, vector
width of the memory operations, prefetches, and the particle-field offsets
in instruction order (loads and stores separately), so the access order can
be compared with the memory order of the fields.

Usage: asm_kernel_loops.py <binary> [--stride 160] [--print]
"""

import re
import sys
import argparse
import subprocess
import collections

TIMER = {1: "pack/density", 2: "unpack/density", 3: "pack/gradient", 4: "unpack/gradient",
         5: "pack/force", 6: "unpack/force"}
INS_RE = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$")
MEM_RE = re.compile(r"(BYTE|WORD|DWORD|QWORD|XMMWORD|YMMWORD|ZMMWORD) PTR \[([^\]]+)\]")
WIDTH = {"BYTE": 1, "WORD": 2, "DWORD": 4, "QWORD": 8, "XMMWORD": 16, "YMMWORD": 32,
         "ZMMWORD": 64}


def disasm(binary):
    out = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-M", "intel", binary],
                         capture_output=True, text=True, check=True).stdout
    ins = []
    for line in out.splitlines():
        m = INS_RE.match(line)
        if m:
            ins.append((int(m.group(1), 16), m.group(2), m.group(3).split("#")[0].strip()))
    return ins


def is_store(mn, ops):
    """memory operand is the destination (first operand) and the op writes it"""
    if not ops:
        return False
    first = ops.split(",")[0]
    return "PTR [" in first and not mn.startswith(("cmp", "test", "prefetch"))


def segments(ins):
    """[(timer, start_index, end_index)]: kernel = rdtsc ... rdtsc with no locked
    instruction in between, followed by 'lock add QWORD PTR [reg+8*k]'"""
    idx = [i for i, (_, mn, _) in enumerate(ins) if mn == "rdtsc"]
    segs = []
    for a, b in zip(idx, idx[1:]):
        if b - a > 3000 or any(ins[k][1] == "lock" for k in range(a, b)):
            continue
        timer = None
        for j in range(b, min(b + 20, len(ins))):
            m = re.match(r"add\s+QWORD PTR \[\w+\+0x([0-9a-f]+)\]", ins[j][2])
            if ins[j][1] == "lock" and m:
                timer = int(m.group(1), 16) // 8
                break
        if timer in TIMER:
            segs.append((timer, a, b))
    return segs


def loops(ins, a, b):
    """backward jumps inside [a, b): (target_index, jump_index)"""
    addr2i = {ins[i][0]: i for i in range(a, b)}
    out = []
    for i in range(a, b):
        mn, ops = ins[i][1], ins[i][2]
        if mn.startswith("j"):
            m = re.match(r"([0-9a-f]+)", ops)
            if m:
                t = int(m.group(1), 16)
                if t in addr2i and addr2i[t] < i:
                    out.append((addr2i[t], i))
    return out


def steps(body):
    """registers advanced by a constant in the loop: {reg: bytes}"""
    out = {}
    for _, mn, ops in body:
        m = re.match(r"(\w+),(0x[0-9a-f]+)$", ops)
        if m and mn in ("add", "sub"):
            v = int(m.group(2), 16)
            if v >= 1 << 63:
                v -= 1 << 64
            out[m.group(1)] = v if mn == "add" else -v
    return out


def line_splits(accs, stride, base_mod, line=64):
    """average number of accesses per particle that cross a cache line, for
    particles at base (base_mod + i*stride) mod line"""
    phases = sorted({(base_mod + i * stride) % line for i in range(line)})
    tot = 0
    for ph in phases:
        tot += sum(1 for o, w in accs if (ph + o) // line != (ph + o + w - 1) // line)
    return tot / len(phases)


def summarise(ins, s, e, stride):
    body = ins[s:e + 1]
    # particle pointer: register advanced by the stride
    preg, unroll = None, 1
    for _, mn, ops in body:
        m = re.match(r"(\w+),0x([0-9a-f]+)$", ops)
        if mn == "add" and m and int(m.group(2), 16) % stride == 0 and \
                int(m.group(2), 16) // stride <= 8:
            preg = m.group(1)
            unroll = int(m.group(2), 16) // stride
    n_load = n_store = n_pref = 0
    allacc = []
    widths = collections.Counter()
    pl, ps = [], []
    for _, mn, ops in body:
        for mm in MEM_RE.finditer(ops):
            if mn.startswith("lea") or mn.startswith("nop"):
                continue
            w, addr = WIDTH[mm.group(1)], mm.group(2)
            if mn.startswith("prefetch"):
                n_pref += 1
                continue
            st = is_store(mn, ops) and ops.startswith(mm.group(0))
            if st:
                n_store += 1
            else:
                n_load += 1
            widths[w] += 1
            ma = re.match(r"(\w+)(?:([+-])0x([0-9a-f]+))?$", addr)
            if ma:
                d = int(ma.group(3), 16) * (1 if ma.group(2) == "+" else -1) if ma.group(3) else 0
                allacc.append((ma.group(1), d, w, st))
            if preg and re.match(rf"{preg}([+-]0x[0-9a-f]+)?$", addr):
                off = re.search(r"([+-])0x([0-9a-f]+)", addr)
                o = 0 if not off else int(off.group(2), 16) * (1 if off.group(1) == "+" else -1)
                (ps if st else pl).append((o, w))
            # read-modify-write ops (vaddps mem is load only; add mem,reg is both)
            if st and not mn.startswith(("mov", "vmov")):
                n_load += 1
    return dict(n_ins=len(body), loads=n_load, stores=n_store, prefetch=n_pref,
                widths=dict(sorted(widths.items())), preg=preg, unroll=unroll, allacc=allacc,
                steps=steps(body),
                part_loads=pl, part_stores=ps)


def bias_of(ins, a, s, preg):
    """displacement added to the particle pointer when it is set up before the loop"""
    for k in range(s - 1, a, -1):
        mn, ops = ins[k][1], ins[k][2]
        if ops.startswith(preg + ","):
            m = re.match(rf"{preg},\[[^\]]*?([+-])0x([0-9a-f]+)\]$", ops)
            if mn == "lea" and m:
                return int(m.group(2), 16) * (1 if m.group(1) == "+" else -1)
            if mn == "lea" or mn == "mov" or mn == "add":
                return 0
    return 0


def timer_after(ins, i):
    """timer index if an rdtsc + 'lock add [reg+8k]' follows instruction i closely"""
    for j in range(i, min(i + 40, len(ins))):
        if ins[j][1] == "rdtsc":
            for k in range(j, min(j + 20, len(ins))):
                m = re.match(r"add\s+QWORD PTR \[\w+(\+0x([0-9a-f]+))?\]", ins[k][2])
                if ins[k][1] == "lock" and m:
                    # no displacement: address precomputed, kernel unknown (0)
                    return int(m.group(2), 16) // 8 if m.group(2) else 0
            return None
    return None


def analyse(binary, stride):
    """kernel loops: backward-jump regions whose exit leads (within a few
    instructions) to the closing rdtsc of a kernel timer"""
    ins = disasm(binary)
    addr2i = {ad: i for i, (ad, _, _) in enumerate(ins)}
    rd = [i for i, (_, mn, _) in enumerate(ins) if mn == "rdtsc"]
    lo, hi = rd[0], rd[-1]
    rdset = set(rd)
    # innermost regions only: drop loops that contain a timer read (event loop)
    regions = sorted((t, j) for t, j in loops(ins, lo, hi)
                     if not any(t <= r <= j for r in rdset)
                     and not any(ins[k][1] == "lock" for k in range(t, j + 1)))
    # merge overlapping / nested backward-jump regions
    merged = []
    for t, j in regions:
        if merged and t <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], j)
            merged[-1][0] = min(merged[-1][0], t)
        else:
            merged.append([t, j])
    res = []
    for s, e in merged:
        timer = None
        # exits: conditional/unconditional jumps leaving the region, or fall-through
        exits = [e + 1]
        for k in range(s, e + 1):
            mn, ops = ins[k][1], ins[k][2]
            m = re.match(r"([0-9a-f]+)", ops)
            if mn.startswith("j") and m and int(m.group(1), 16) in addr2i:
                t = addr2i[int(m.group(1), 16)]
                if t < s or t > e:
                    exits.append(t)
        for x in exits:
            timer = timer_after(ins, x)
            if timer is not None:
                break
        if timer is None:
            continue
        start = max(i for i in rd if i < s)
        sm = summarise(ins, s, e, stride)
        bias = bias_of(ins, start, s, sm["preg"]) if sm["preg"] else 0
        sm["bias"] = bias
        # offsets within the particle (folds unrolled copies)
        sm["part_loads"] = [((o + bias) % stride, w) for o, w in sm["part_loads"]]
        sm["part_stores"] = [((o + bias) % stride, w) for o, w in sm["part_stores"]]
        un = sm["unroll"]
        sm["part_splits"] = line_splits(sm["part_loads"] + sm["part_stores"], stride, 0) / un
        # AoS transfer buffer: other register advanced in the loop and stored through
        bsplit, binfo = 0.0, ""
        for reg, st in sm["steps"].items():
            if reg == sm["preg"] or st <= 0:
                continue
            acc = [(d, w) for r, d, w, isst in sm["allacc"] if r == reg]
            if not acc or not any(isst for r, d, w, isst in sm["allacc"] if r == reg):
                continue
            b = bias_of(ins, start, s, reg)
            bstride = st // un
            acc = [((d + b) % bstride if bstride else d + b, w) for d, w in acc]
            bsplit += line_splits(acc, bstride, 0) / un
            binfo += f"{reg}: stride {bstride} B, {len(acc)} accesses; "
        sm["buf_splits"], sm["buf_info"] = bsplit, binfo
        res.append((TIMER.get(timer, "unknown"), ins[s][0], sm,
                    [f"{ins[k][0]:x}: {ins[k][1]} {ins[k][2]}" for k in range(s, e + 1)]))
    # a timer added through a precomputed address: name it by elimination
    missing = [k for k in TIMER.values() if k not in {r[0] for r in res}]
    if len(missing) == 1:
        res = [(missing[0] if r[0] == "unknown" else r[0],) + r[1:] for r in res]
    order = list(TIMER.values()) + ["unknown"]
    return sorted(res, key=lambda r: (order.index(r[0]), r[1]))


def inversions(acc):
    """accesses issued at a lower address than the previous one"""
    o = [x for x, _ in acc]
    return sum(1 for a, b in zip(o, o[1:]) if b < a)


def md_compare(binaries, stride):
    """markdown table: one row per (binary, kernel)"""
    L = ["| binary | kernel | unroll | instructions | loads | stores | prefetch | access widths "
         "(B: count) | particle accesses in issue order (offset:width) | out-of-order "
         "| line-crossing per particle (particle / buffer) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, b in binaries:
        for kern, addr, sm, _ in analyse(b, stride):
            acc = sm["part_loads"] + [(o, w) for o, w in sm["part_stores"]
                                      if (o, w) not in sm["part_loads"]]
            L.append(f"| {name} | {kern} | {sm['unroll']} | {sm['n_ins']} | {sm['loads']} | "
                     f"{sm['stores']} | {sm['prefetch']} | "
                     + ", ".join(f"{w}: {c}" for w, c in sm["widths"].items()) + " | "
                     + " ".join(f"{o}:{w}" for o, w in acc) + f" | {inversions(sm['part_loads'])} | "
                     f"{sm['part_splits']:.2f} / {sm['buf_splits']:.2f} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("binary")
    ap.add_argument("--stride", type=int, default=160)
    ap.add_argument("--print", action="store_true", help="print the loop bodies")
    ap.add_argument("--md", nargs="*", metavar="NAME=BINARY",
                    help="print a markdown comparison table of these binaries instead")
    a = ap.parse_args()
    if a.md:
        print(md_compare([x.split("=", 1) for x in [f"main={a.binary}"] + a.md], a.stride))
        return
    for kern, addr, sm, body in analyse(a.binary, a.stride):
        print(f"{kern} loop@{addr:x}: unroll {sm['unroll']}, {sm['n_ins']} ins, {sm['loads']} loads, {sm['stores']} stores, "
              f"{sm['prefetch']} prefetch, widths {sm['widths']}, particle ptr {sm['preg']}")
        print(f"   particle loads (offset:width) {[f'{o}:{w}' for o, w in sm['part_loads']]}")
        print(f"   particle stores {[f'{o}:{w}' for o, w in sm['part_stores']]}")
        print(f"   line-crossing accesses per particle: particle {sm['part_splits']:.2f}, "
              f"buffer {sm['buf_splits']:.2f} ({sm['buf_info']})")
        if a.print:
            for line in body:
                print("     " + line)


if __name__ == "__main__":
    main()
