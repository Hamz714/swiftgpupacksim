#!/usr/bin/env python3
"""
Summarise Intel (icx) optimisation reports of the GPU pack/unpack functions.

Reads <optdir>/raw/<split>_<layout>_<buffer>/ipo_out.optrpt (written by
sim/optreport_configs.sh) and, for every pack/unpack function (density,
gradient, force), classifies the loops that come from the pack-function header:

  V<n>        vectorised, vector length n (xU: unroll/interleave factor);
              V<n>m: multiversioned for data dependence, i.e. the vector version
              only runs if a run-time alias check passes (else a scalar
              fall-back loop runs; fall-back and remainder loops are not listed)
  memcpy/memset  loop replaced by a library memcpy/memset call (copy of a
              contiguous array; in practice as good as or better than V<n>)
  N:<reason>  not vectorised; reason from the remark:
                dep     assumed vector dependence (the compiler cannot prove
                        that buffer stores and particle loads do not alias)
                cost    vectorisation possible but judged inefficient
                switch / call / exit   control flow the vectoriser rejects
  [a->b]      a source loops, b loops left after the compiler fused loops

Usage: optreport_summary.py <optdir> <sim dir> [-o summary.md]
"""
import argparse
import collections
import glob
import os
import re

FUNCS = [
    "gpu_pack_part_density",
    "gpu_pack_part_gradient",
    "gpu_pack_part_force",
    "gpu_unpack_part_density",
    "gpu_unpack_part_gradient",
    "gpu_unpack_part_force",
]
SHORT = {f: f.replace("gpu_", "").replace("_part_", " ") for f in FUNCS}
SPLITS = ["none", "by-struct", "by-element", "by-type", "by-struct-and-type"]
LAYOUT_ORDER = ["soa", "aos", "upstream", "random-order", "pack-gradient",
                "pack-gradient-type", "pack-force", "pack-force-type",
                "pack-shared", "pack-shared-type"]
REASONS = [
    ("15344", "dep"), ("15335", "cost"), ("15535", "switch"), ("15527", "call"),
    ("15520", "exit"), ("15579", "exit"), ("15310", "op"),
]
BEGIN = re.compile(r"LOOP BEGIN at (\S+) \((\d+), \d+\)")


def function_ranges(header):
    """[(start line, function name)] of the pack/unpack functions in a header"""
    out = []
    with open(header) as fp:
        for n, line in enumerate(fp, 1):
            m = re.search(r"INLINE static void (gpu_(?:un)?pack_part_(?:density|gradient|force))\s*\(", line)
            if m:
                out.append((n, m.group(1)))
    assert len(out) == 6, (header, out)
    return out


def func_of(line, ranges):
    name = None
    for start, f in ranges:
        if start <= line:
            name = f
    return name


def parse_report(fname):
    """list of loop dicts for loops in gpu_part_pack_functions headers"""
    loops, stack = [], []
    with open(fname) as fp:
        for raw in fp:
            line = raw.strip()
            m = BEGIN.match(line)
            if m:
                loop = {"file": os.path.basename(m.group(1)), "line": int(m.group(2)),
                        "tags": [], "remarks": []}
                stack.append(loop)
                if "gpu_part_pack_functions_" in loop["file"]:
                    loops.append(loop)
                continue
            if line.startswith("LOOP END"):
                if stack:
                    stack.pop()
                continue
            if stack:
                if line.startswith("<") and line.endswith(">"):
                    stack[-1]["tags"].append(line)
                elif line.startswith("remark #"):
                    stack[-1]["remarks"].append(line)
    return loops


def classify(loop):
    """None for loops to ignore, else ('V', len, unroll) / ('N', reason) / ('fused',)"""
    rem = " ".join(loop["remarks"])
    tags = " ".join(loop["tags"])
    if "Remainder" in tags or "Peeled" in tags or "#15615" in rem:
        return None  # remainder/peel loops, scalar fall-back of multiversioning
    if "#25046" in rem:  # Loop lost in Fusion
        return ("fused",)
    if "#15300" in rem or "#15301" in rem:
        vl = re.search(r"#15305: vectorization support: vector length (\d+)", rem)
        un = re.search(r"unroll factor set to (\d+)", rem)
        return ("V", int(vl.group(1)) if vl else 0, int(un.group(1)) if un else 1,
                "#25228" in rem)
    if "#25399" in rem:
        return ("C", "memcpy" + ("m" if "#25228" in rem else ""))
    if "#25408" in rem:
        return ("C", "memset" + ("m" if "#25228" in rem else ""))
    for code, reason in REASONS:
        if "#" + code in rem:
            if reason == "dep":
                pairs = re.findall(r"assumed \w+ dependence between \[ (\S+) .*?\] and \[ (\S+) ", rem)
                kinds = set()
                for a, b in pairs:
                    ka = "buf" if "gpu_part_buffer_access" in a or "gpu_part_structs" in a else "part"
                    kb = "buf" if "gpu_part_buffer_access" in b or "gpu_part_structs" in b else "part"
                    kinds.add("/".join(sorted((ka, kb))))
                return ("N", "dep" + ("(" + ",".join(sorted(kinds)) + ")" if kinds else ""))
            return ("N", reason)
    if "#25436" in rem:
        return ("N", "unrolled")
    return ("N", "none")  # no vectorisation remark


def cell(results):
    """results: list of (line, class) for one function -> compact text"""
    if not results:
        return "-"
    nsrc = len({l for l, c in results})
    eff = [(l, c) for l, c in results if c[0] != "fused"]
    # one entry per source line: a vectorised version wins over others
    best = {}
    for l, c in eff:
        if l not in best or (c[0] in "VC" and best[l][0] == "N"):
            best[l] = c
    counts = collections.Counter()
    for c in best.values():
        if c[0] == "C":
            counts[c[1]] += 1
        elif c[0] == "V":
            counts["V%d" % c[1] + ("m" if c[3] else "") + ("x%d" % c[2] if c[2] > 1 else "")] += 1
        else:
            counts["N:" + c[1]] += 1
    parts = [(k if v == 1 else "%dx%s" % (v, k))
             for k, v in sorted(counts.items(), key=lambda kv: (kv[0][0] == "N", kv[0]))]
    if len(counts) == 1:
        parts = [next(iter(counts))]
    txt = " ".join(parts)
    if nsrc != len(best):
        txt += " [%d->%d]" % (nsrc, len(best))
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("optdir")
    ap.add_argument("simdir")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()

    table = collections.defaultdict(dict)   # (buffer) -> {(func, split, layout): cell}
    layouts = collections.defaultdict(set)
    detail = []
    stats = collections.Counter()
    for d in sorted(glob.glob(os.path.join(args.optdir, "raw", "*"))):
        cfg = os.path.basename(d)
        rpt = os.path.join(d, "ipo_out.optrpt")
        if not os.path.exists(rpt):
            continue
        buffer = cfg.rsplit("_", 1)[1]
        split = next(s for s in sorted(SPLITS, key=len, reverse=True) if cfg.startswith(s + "_"))
        layout = cfg[len(split) + 1: -len(buffer) - 1]
        layouts[buffer].add(layout)
        loops = parse_report(rpt)
        per_func = collections.defaultdict(list)
        files = set()
        for lp in loops:
            files.add(lp["file"])
            hdr = os.path.join(args.simdir, "src", "gpu_part_pack_functions", lp["file"])
            f = func_of(lp["line"], function_ranges(hdr))
            c = classify(lp)
            if f is None or c is None:
                continue
            per_func[f].append((lp["line"], c))
            if c[0] in ("V", "fused"):
                kind = c[0]
            elif c[0] == "C":
                kind = c[1].rstrip("m")
            else:
                kind = "N:" + c[1].split("(")[0]
            stats[(buffer, kind)] += 1
        for f in FUNCS:
            table[buffer][(f, split, layout)] = cell(per_func.get(f, []))
        detail.append(f"{cfg}: pack header {', '.join(sorted(files))}")

    lines = []
    for buffer in ["aos", "soa"]:
        cols = [l for l in LAYOUT_ORDER if l in layouts[buffer]]
        lines.append(f"\n### {buffer.upper()} buffers\n")
        lines.append("| function | split | " + " | ".join(cols) + " |")
        lines.append("|---|---|" + "---|" * len(cols))
        for f in FUNCS:
            for s in SPLITS:
                row = [table[buffer].get((f, s, l), "") for l in cols]
                if any(row):
                    lines.append(f"| {SHORT[f]} | {s} | " + " | ".join(row) + " |")
        tot = {k[1]: v for k, v in stats.items() if k[0] == buffer}
        lines.append("\nLoop counts (" + buffer + " buffers, all configs, after fusion): " +
                     ", ".join(f"{k}: {v}" for k, v in sorted(tot.items())))
    out = "\n".join(lines) + "\n\n<details><summary>pack headers per configuration</summary>\n\n" + \
        "\n".join("- " + d for d in detail) + "\n\n</details>\n"
    if args.out:
        with open(args.out, "w") as fp:
            fp.write(out)
    print(out)


if __name__ == "__main__":
    main()
