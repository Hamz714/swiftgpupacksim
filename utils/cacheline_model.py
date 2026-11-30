#!/usr/bin/env python3
"""
Cache-line model of the global-var pack/unpack kernels for every particle
layout, compared with the measured kernel times.

1. Particle fields per kernel: every part_*_global accessor in each pack/unpack
   function (pack reads, unpack read-modify-writes; part_is_active_global reads
   time_bin), taken from the preprocessed pack-function file that
   gpu_part_pack_functions.h selects for the layout and split (helpers from
   sim/check_buffer_field_writes.py). Accessors are grouped per top-level loop.
2. Byte offsets: each accessor's getter in realisations/<layout>/hydro_part.h
   gives the particle array and member path; a generated C file evaluates
   offsetof/sizeof/_Alignof against the realisation headers with a config.h
   from the dine2 build (layout macro switched) and is compiled with -S; the
   numbers are read from the assembly (nothing is run).
3. lines_pp: distinct 64-byte lines per particle when streaming over
   consecutive particles (exact over one period lcm(stride, 64)); arrays are
   allocated with SWIFT_PART_ALIGNMENT (>= 64). For a struct whose size is a
   multiple of 64 this is the per-particle line count; for soa it is
   bytes/64 per array. lines_iso = distinct lines of one particle alone,
   averaged over the start offsets in a period (no sharing between
   neighbours). Line passes per split = sum over the kernel's loops of the
   lines_pp of the fields that loop touches.
4. Comparison with the measured times (same data and per-task times as
   plot_buffer_layouts_paperstyle.py / best_split_per_kernel.py).
"""

import os
import re
import sys
import csv
import math
import argparse
import subprocess
import collections
import numpy as np
from scipy.stats import spearmanr
import matplotlib
from matplotlib import pyplot as plt

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "sim"))
import check_buffer_field_writes as cbf  # noqa: E402
from plot_buffer_layouts_paperstyle import (read_buffer, noise_pairs, series_style,  # noqa: E402
                                            SPLITS, SPLIT_LABEL, LAYOUTS, TASKS, SAME_CODE)
from best_split_per_kernel import analyse, SPLIT_ORDER, KERNEL_SHORT  # noqa: E402
from plotting_utils import mydpi  # noqa: E402

LINE = 64
REALDIR = {l: l.replace("-", "_") for l in LAYOUTS}
KERNEL_OF = dict(zip(cbf.FUNCS, TASKS))
ACC_RE = re.compile(r"\bpart_(?:get|set)_(?:const_)?(\w+?)(?:_ind)?(?:_p)?_global\s*\(")
ACTIVE_RE = re.compile(r"\bpart_is_active_global\s*\(")
LIMITER = "timestep_limiter_min_ngb_time_bin"

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("results", help="RESULTS root (contains dine2_index_buffer-*, gn002_index_...)")
parser.add_argument("--config", required=True,
                    help="config.h of a dine2 build (layout macro is replaced per layout)")
parser.add_argument("--cc", default="icx")
parser.add_argument("--cflags", default="-march=sapphirerapids -qopenmp -O3 -mavx512vbmi",
                    help="dine2 build CFLAGS without -ipo/-Werror; sapphirerapids = Xeon Gold 6430")
parser.add_argument("-o", "--outdir", default=None, help="default <results>/cacheline_model")
parser.add_argument("--no-tex", action="store_true")
MACHINES = [("dine2", "dine2_index", ["EAGLE25_64threads", "Gresho256_64threads"]),
            ("gn002", "gn002_index", ["EAGLE25_72threads", "Gresho256_72threads"])]


# ---------------------------------------------------------------- accessors
def loops_of(body):
    """list of top-level for-loop texts in a function body"""
    out, pos = [], 0
    while True:
        m = re.search(r"\bfor\s*\(", body[pos:])
        if not m:
            break
        start = pos + m.start()
        b = body.index("{", start)
        depth, k = 0, b
        while True:
            if body[k] == "{":
                depth += 1
            elif body[k] == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        out.append(body[start:k + 1])
        pos = k + 1
    return out


def names_in(text):
    n = []
    for q in ACC_RE.findall(text):
        n.append("limiter" if q == LIMITER else q)
    n += ["time_bin"] * len(ACTIVE_RE.findall(text))
    return n


def kernel_accesses():
    """acc[layout][split][kernel] = list of loops, each a sorted list of field names;
    eff[layout][split] = split whose code runs"""
    acc, eff = {}, {}
    for layout in LAYOUTS:
        macro = cbf.LAYOUTS[layout]
        acc[layout], eff[layout] = {}, {}
        for split in SPLITS:
            used = cbf.effective_split(split, macro)
            eff[layout][split] = used
            bodies = cbf.functions(cbf.preprocess(used, macro))
            acc[layout][split] = {}
            for f in cbf.FUNCS:
                loops = loops_of(bodies[f])
                per = [sorted(set(names_in(lp))) for lp in loops]
                allnames = set(names_in(bodies[f]))
                assert allnames == set().union(*per), (layout, split, f)
                acc[layout][split][KERNEL_OF[f]] = per
    return acc, eff


# ---------------------------------------------------------------- offsets
GETTER_RE = r"INLINE\s+([\w\s\*]+?)\s*\n\s*part_get_{}_global\(const ptrdiff_t pind\)\s*\{{(.*?)\n\}}"


def getter(src, name):
    m = re.search(GETTER_RE.format(name), src, re.S)
    if not m:
        raise RuntimeError("no getter part_get_%s_global" % name)
    rtype, body = m.group(1).strip(), m.group(2)
    a = re.search(r"struct (\w+)\* restrict (\w+) = global_hydro_part_arrays\.(\w+) \+ pind;", body)
    r = re.search(r"return &?%s->([\w\.\[\]]+);" % a.group(2), body)
    return dict(struct=a.group(1), array=a.group(3), path=r.group(1), ctype=rtype)


def offsets(layout, names, cfg_src, workdir, cc, cflags):
    """compiler-derived offset/size of each field, stride and alignment of its struct"""
    src = open(os.path.join(REPO, "sim", "src", "realisations", REALDIR[layout],
                            "hydro_part.h")).read()
    info = {}
    for n in sorted(names):
        g = getter(src, "limiter_data" if n == "limiter" else n)
        if n == "limiter":
            g["path"] += "._min_ngb_time_bin"
            g["ctype"] = "timebin_t"
        info[n] = g
    # build tree: copy of sim/src + config.h with this layout's macro
    d = os.path.join(workdir, layout, "sim")
    if not os.path.isdir(os.path.join(d, "src")):
        os.makedirs(d, exist_ok=True)
        subprocess.run(["cp", "-r", os.path.join(REPO, "sim", "src"), d], check=True)
    cfg = re.sub(r"#define SPHENIX_\w+_PARTICLE 1", "/* layout macro set below */", cfg_src)
    cfg += "\n#define %s 1\n" % cbf.LAYOUTS[layout]
    open(os.path.join(d, "config.h"), "w").write(cfg)
    C = ["#include <stddef.h>", '#include "hydro_part.h"', "#define K __attribute__((used)) const long"]
    for k, n in enumerate(sorted(info)):
        g = info[n]
        C += [f"K cl_off_{k} = offsetof(struct {g['struct']}, {g['path']});",
              f"K cl_size_{k} = sizeof(((struct {g['struct']} *)0)->{g['path']});",
              f"K cl_stride_{k} = sizeof(struct {g['struct']});",
              f"K cl_align_{k} = _Alignof(struct {g['struct']});"]
    C.append("K cl_part_align = SWIFT_PART_ALIGNMENT;")
    open(os.path.join(d, "src", "cacheline_offsets.c"), "w").write("\n".join(C) + "\n")
    cmd = ([cc] + cflags.split() + ["-DWITH_CUDA", "-I.", "-Iswift_placeholders",
                                    "-Iswift_placeholders/cuda", "-S", "-o",
                                    "cacheline_offsets.s", "cacheline_offsets.c"])
    p = subprocess.run(cmd, cwd=os.path.join(d, "src"), capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{layout}: compile failed\n{p.stderr[-3000:]}")
    asm = open(os.path.join(d, "src", "cacheline_offsets.s")).read()
    val = {m.group(1): int(m.group(2)) for m in
           re.finditer(r"^(cl_\w+):\s*\n\s*\.quad\s+(-?\d+)", asm, re.M)}
    for k, n in enumerate(sorted(info)):
        for q in ["off", "size", "stride", "align"]:
            info[n][q] = val[f"cl_{q}_{k}"]
    return info, val["cl_part_align"], " ".join(cmd)


# ---------------------------------------------------------------- line model
def lines(fields, info):
    """(lines_pp streaming, lines_iso, n_bytes) for a set of field names"""
    by_arr = collections.defaultdict(list)
    for n in fields:
        by_arr[(info[n]["array"], info[n]["stride"])].append((info[n]["off"], info[n]["size"]))
    lpp = liso = 0.0
    for (arr, S), iv in by_arr.items():
        P = S * LINE // math.gcd(S, LINE)
        npart, nl = P // S, P // LINE
        allset, iso = set(), 0
        for i in range(npart):
            one = set()
            for o, sz in iv:
                for b in range(sz):
                    one.add((i * S + o + b) // LINE % nl)
            iso += len(one)
            allset |= one
        lpp += len(allset) / npart
        liso += iso / npart
    nbytes = sum(info[n]["size"] for n in fields)
    return lpp, liso, nbytes


def model(acc, info):
    """M[layout][kernel] = dict with fields, n_bytes, lines_pp, ... and per split loops/passes"""
    M = {}
    for l in LAYOUTS:
        M[l] = {}
        for t in TASKS:
            fields = sorted(set().union(*acc[l]["none"][t]))
            lpp, liso, nb = lines(fields, info[l])
            row = dict(fields=fields, n_fields=sum(info[l][n]["size"] // elsize(info[l][n])
                                                    for n in fields),
                       n_bytes=nb, lines_pp=lpp, lines_iso=liso, eff=nb / (LINE * lpp),
                       types=sorted(set(base_type(info[l][n]["ctype"]) for n in fields)),
                       arrays=sorted(set(info[l][n]["array"] for n in fields)))
            for s in SPLITS:
                loops = acc[l][s][t]
                row["loops_" + s] = len(loops)
                row["passes_" + s] = sum(lines(lp, info[l])[0] for lp in loops)
            M[l][t] = row
    return M


def base_type(ct):
    return ct.replace("const", "").replace("*", "").strip()


def elsize(g):
    return {"double": 8, "float": 4, "timebin_t": 1, "char": 1, "int": 4,
            "long long": 8}.get(base_type(g["ctype"]), g["size"])


# ---------------------------------------------------------------- outputs
def write_fields(info, palign, cmds, outdir):
    f = os.path.join(outdir, "layout_fields.csv")
    with open(f, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["layout", "field", "ctype", "array", "struct", "member", "offset", "size",
                    "struct_size", "struct_align", "array_align"])
        for l in LAYOUTS:
            for n in sorted(info[l], key=lambda n: (info[l][n]["array"], info[l][n]["off"])):
                g = info[l][n]
                w.writerow([l, n, g["ctype"], g["array"], g["struct"], g["path"], g["off"],
                            g["size"], g["stride"], g["align"], palign[l]])
    print("written", f)
    L = ["# Particle fields touched by the 6 kernels: compiler-derived offsets", "",
         "Generated C (offsetof/sizeof/_Alignof against each realisation, config.h of the dine2 "
         "build with the layout macro switched), compiled with -S; values read from the assembly.",
         "", "Command (per layout): `" + cmds["aos"].replace(" -o cacheline_offsets.s", "") + "`",
         "", "Particle arrays allocated with SWIFT_PART_ALIGNMENT = "
         + ", ".join(sorted(set(str(v) for v in palign.values()))) + " bytes.", ""]
    for l in LAYOUTS:
        arrs = sorted(set((g["array"], g["struct"], g["stride"], g["align"])
                          for g in info[l].values()))
        L.append(f"## {l}")
        L.append("arrays: " + "; ".join(f"`{a}` (struct {s}, size {S} B, align {al})"
                                         for a, s, S, al in arrs))
        L.append("")
        L.append("| field | type | array | member | offset | size | 64 B block from struct start |")
        L.append("|---|---|---|---|---|---|---|")
        for n in sorted(info[l], key=lambda n: (info[l][n]["array"], info[l][n]["off"])):
            g = info[l][n]
            l0, l1 = g["off"] // LINE, (g["off"] + g["size"] - 1) // LINE
            L.append(f"| {n} | {g['ctype']} | {g['array']} | {g['path']} | {g['off']} | "
                     f"{g['size']} | {l0}{'-' + str(l1) if l1 != l0 else ''} |")
        L.append("")
    f = os.path.join(outdir, "layout_fields.md")
    open(f, "w").write("\n".join(L) + "\n")
    print("written", f)


def write_model(M, outdir):
    f = os.path.join(outdir, "kernel_model.csv")
    cols = (["layout", "kernel", "n_fields", "n_bytes", "lines_pp", "lines_iso", "efficiency",
             "types", "arrays", "fields"] + [f"loops_{s}" for s in SPLIT_ORDER]
            + [f"passes_{s}" for s in SPLIT_ORDER])
    with open(f, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(cols)
        for l in LAYOUTS:
            for t in TASKS:
                r = M[l][t]
                w.writerow([l, t, r["n_fields"], r["n_bytes"], f"{r['lines_pp']:.4f}",
                            f"{r['lines_iso']:.4f}", f"{r['eff']:.4f}", " ".join(r["types"]),
                            " ".join(r["arrays"]), " ".join(r["fields"])]
                           + [r["loops_" + s] for s in SPLIT_ORDER]
                           + [f"{r['passes_' + s]:.4f}" for s in SPLIT_ORDER])
    print("written", f)
    L = ["# Cache-line model per layout x kernel", "",
         "n_fields = scalar components (x, v, rot_v, a_hydro count 3); n_bytes = useful bytes per "
         "particle; lines_pp = distinct 64 B lines per particle streaming over consecutive "
         "particles (by-particle loop); lines_iso = lines of one particle alone (no sharing with "
         "neighbours), averaged over start offsets; eff = n_bytes / (64 lines_pp). Unpack kernels "
         "read-modify-write their fields and read time_bin (part_is_active) in every loop. "
         "loops / passes: number of loops over the cell and line passes per particle (sum over "
         "loops of lines_pp) for each split, using the code that split actually runs.", ""]
    for t in TASKS:
        L += [f"## {t}", "",
              "| layout | n_fields | n_bytes | lines_pp | lines_iso | eff | types | "
              + " | ".join(f"{SPLIT_LABEL[s]} loops/passes" for s in SPLIT_ORDER) + " |",
              "|" + "---|" * (7 + len(SPLIT_ORDER))]
        for l in LAYOUTS:
            r = M[l][t]
            L.append(f"| {l} | {r['n_fields']} | {r['n_bytes']} | {r['lines_pp']:.2f} | "
                     f"{r['lines_iso']:.2f} | {r['eff']:.2f} | {' '.join(r['types'])} | "
                     + " | ".join(f"{r['loops_' + s]} / {r['passes_' + s]:.2f}"
                                  for s in SPLIT_ORDER) + " |")
        L.append("")
    f = os.path.join(outdir, "kernel_model.md")
    open(f, "w").write("\n".join(L) + "\n")
    print("written", f)


def plot_scatter(M, res, title, fname):
    ref = res["none"]["aos"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    rhos = []
    for k, t in enumerate(TASKS):
        ax = axes[k // 3, k % 3]
        xs, ys = [], []
        # layouts with the same lines_pp: spread them by a small x offset so all are
        # visible (Spearman uses the exact values)
        groups = collections.defaultdict(list)
        for l in LAYOUTS:
            if l in res["none"]:
                groups[round(M[l][t]["lines_pp"], 6)].append(l)
        span = max(groups) - min(groups) if len(groups) > 1 else 1.0
        for i, l in enumerate(LAYOUTS):
            if l not in res["none"]:
                continue
            x, y = M[l][t]["lines_pp"], res["none"][l][k] / ref[k]
            g = groups[round(x, 6)]
            dx = (g.index(l) - (len(g) - 1) / 2) * 0.018 * span
            st = series_style(i)
            ax.plot([x + dx], [y], linestyle="none", marker=st["marker"],
                    markerfacecolor="none", markeredgecolor=st["color"], markeredgewidth=1.8,
                    markersize=9)
            xs.append(x)
            ys.append(y)
        rho, p = spearmanr(xs, ys)
        rhos.append(rho)
        # Spearman value under the panel title, outside the data area
        ax.set_title(t + "\n" + rf"Spearman $\rho$ = {rho:.2f} (p = {p:.2g})", fontsize=11)
        ax.grid(alpha=0.3)
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        if k >= 3:
            ax.set_xlabel("lines_pp (64 B lines per particle, by-particle loop)")
        if k % 3 == 0:
            ax.set_ylabel("kernel time / ref (aos particles, by-particle)", fontsize=10)
    h = [plt.Line2D([], [], linestyle="none", marker=series_style(i)["marker"],
                    markerfacecolor="none", markeredgecolor=series_style(i)["color"],
                    markeredgewidth=1.8, markersize=8) for i in range(len(LAYOUTS))]
    fig.legend(h, LAYOUTS, ncol=5, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 0.88))
    fig.suptitle(title + "\nby-particle kernel time vs modelled cache lines per particle, "
                 "one point per particle layout (layouts with equal lines_pp shifted slightly "
                 "in x)", fontsize=10, y=0.995)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.08, top=0.82, wspace=0.18, hspace=0.35)
    fig.savefig(fname, dpi=mydpi, bbox_inches="tight")
    plt.close(fig)
    print("written", fname)
    return rhos


def ranks_corr(a, b):
    r, p = spearmanr(a, b)
    return r, p


def main():
    args = parser.parse_args()
    if args.no_tex:
        matplotlib.rcParams["text.usetex"] = False
    outdir = args.outdir or os.path.join(args.results, "cacheline_model")
    os.makedirs(outdir, exist_ok=True)
    acc, eff = kernel_accesses()
    names = {l: set(n for s in SPLITS for t in TASKS for lp in acc[l][s][t] for n in lp)
             for l in LAYOUTS}
    cfg_src = open(args.config).read()
    info, palign, cmds = {}, {}, {}
    for l in LAYOUTS:
        info[l], palign[l], cmds[l] = offsets(l, names[l], cfg_src,
                                              os.path.join(outdir, "offsets_build"),
                                              args.cc, args.cflags)
    write_fields(info, palign, cmds, outdir)
    M = model(acc, info)
    write_model(M, outdir)

    # ---------------- measured data
    S = ["# Cache-line model vs measured kernel times", "",
         "Spearman rank correlation across the 10 layouts of the by-particle kernel time "
         "(/ same kernel, aos particles, by-particle) with lines_pp.", "",
         "| machine | experiment | buffer | " + " | ".join(TASKS) + " |",
         "|" + "---|" * (3 + len(TASKS))]
    gainrows = ["", "## Gain from the best split vs data volume", "",
                "Spearman across all 60 (layout, kernel) cells of best-split/by-particle "
                "(turn-33 definition; 1 = by-particle best) with n_bytes, lines_pp and the "
                "by-element loop count. Negative = more data -> larger gain from splitting.", "",
                "| machine | experiment | buffer | vs n_bytes | vs lines_pp | vs n_loops(by-element) "
                "| vs eff |", "|---|---|---|---|---|---|---|"]
    an_all, res_all, noise_all = {}, {}, {}
    winrows = ["", "## Do clear split wins add line passes?", "",
               "Cells (layout, kernel) whose best split is not by-particle and not within noise; "
               "of those, how many run a split whose modelled line passes are <= 1.05 x the "
               "by-particle passes (i.e. splitting re-reads no extra lines).", "",
               "| machine | experiment | buffer | clear split wins | of which no extra passes |",
               "|---|---|---|---|---|"]
    for machine, prefix, exps in MACHINES:
        for exp in exps:
            experiment, nthr = exp.rsplit("_", 1)
            nthreads = int(nthr[: -len("threads")])
            for buffer in ["aos", "soa"]:
                res, commits = read_buffer(os.path.join(args.results, prefix), buffer,
                                           experiment, nthreads)
                title = (f"{'gn002 (shared node)' if machine == 'gn002' else machine}, {experiment}, {nthreads} threads, "
                         f"{'AoS' if buffer == 'aos' else 'SoA'} buffers")
                rhos = plot_scatter(M, res, title, os.path.join(
                    outdir, f"{prefix}_{exp}_{buffer}-buffers_lines_vs_time.png"))
                S.append(f"| {machine} | {exp} | {buffer} | "
                         + " | ".join(f"{r:.2f}" for r in rhos) + " |")
                an, noise, knoise = analyse(res)
                an_all[(machine, exp, buffer)] = an
                res_all[(machine, exp, buffer)] = res
                noise_all[(machine, exp, buffer)] = (noise, knoise)
                g, nb, lp, nl, ef = [], [], [], [], []
                for l in LAYOUTS:
                    for k, t in enumerate(TASKS):
                        g.append(an[l]["best"][k]["ratio"])
                        nb.append(M[l][t]["n_bytes"])
                        lp.append(M[l][t]["lines_pp"])
                        nl.append(M[l][t]["loops_by-element"])
                        ef.append(M[l][t]["eff"])
                gainrows.append(f"| {machine} | {exp} | {buffer} | "
                                + " | ".join(f"{ranks_corr(g, v)[0]:.2f}" for v in (nb, lp, nl, ef))
                                + " |")
                # do clear split wins add line passes? (passes(best split) / passes(by-particle))
                nw = nfree = 0
                for l in LAYOUTS:
                    for k, t in enumerate(TASKS):
                        b = an[l]["best"][k]
                        if b["split"] == "none" or b["tilde"]:
                            continue
                        nw += 1
                        q = M[l][t]["passes_" + b["split"]] / M[l][t]["passes_none"]
                        nfree += q <= 1.05
                winrows.append(f"| {machine} | {exp} | {buffer} | {nw} | {nfree} |")
    # range per kernel
    S += ["", "Range per kernel over the 8 machine/experiment/buffer cases: "]
    rows = [r for r in S if r.startswith("| dine2") or r.startswith("| gn002")]
    vals = np.array([[float(x) for x in r.strip("|").split("|")[3:]] for r in rows])
    S.append(", ".join(f"{t} {vals[:, k].min():.2f} to {vals[:, k].max():.2f}"
                       for k, t in enumerate(TASKS)))
    S += gainrows + winrows

    # best split table (dine2 EAGLE25)
    a_s = an_all[("dine2", "EAGLE25_64threads", "soa")]
    a_a = an_all[("dine2", "EAGLE25_64threads", "aos")]
    T = ["", "## Best split per kernel vs data volume (dine2 EAGLE25_64threads)", "",
         "best split (ratio to by-particle, `~` within noise) from the turn-33 analysis; "
         "n_loops = loops of the by-element code for that layout; [q] = modelled line passes of "
         "that split / by-particle passes.", ""]
    with open(os.path.join(outdir, "bestsplit_vs_volume_dine2_EAGLE25.csv"), "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["kernel", "layout", "n_bytes", "lines_pp", "eff", "n_loops_by-element",
                    "best_soa_buf", "ratio_soa_buf", "best_aos_buf", "ratio_aos_buf"])
        for k, t in enumerate(TASKS):
            T += [f"### {t}", "", "| layout | n_bytes | lines_pp | eff | n_loops(by-element) | "
                  "best split, SoA buf | best split, AoS buf |", "|---|---|---|---|---|---|---|"]
            for l in sorted(LAYOUTS, key=lambda l: M[l][t]["lines_pp"]):
                r = M[l][t]
                bs, ba = a_s[l]["best"][k], a_a[l]["best"][k]
                c = lambda b: f"{SPLIT_LABEL[b['split']]} {b['ratio']:.2f}{'~' if b['tilde'] else ''}"
                q = lambda b: r["passes_" + b["split"]] / r["passes_none"]
                T.append(f"| {l} | {r['n_bytes']} | {r['lines_pp']:.2f} | {r['eff']:.2f} | "
                         f"{r['loops_by-element']} | {c(bs)} [{q(bs):.2f}] | {c(ba)} [{q(ba):.2f}] |")
                w.writerow([t, l, r["n_bytes"], f"{r['lines_pp']:.4f}", f"{r['eff']:.4f}",
                            r["loops_by-element"], bs["split"], f"{bs['ratio']:.4f}", ba["split"],
                            f"{ba['ratio']:.4f}"])
            T.append("")
    f = os.path.join(outdir, "model_vs_measured.md")
    open(f, "w").write("\n".join(S + T) + "\n")
    print("written", f)

    # ---------------- upstream vs aos (and vs others)
    U = ["# Where is upstream faster?", "",
         "aos and upstream always run the same pack-function file for every split "
         "(gpu_part_pack_functions.h: by-struct -> by-particle code, by-struct-and-type -> "
         "by-type code). Differences between them come from the field order only.",
         "noise = max |ratio-1| of the identical-code pairs (totals), as in turns 29/33; "
         "kn = same pairs per kernel (information).", ""]
    U += ["## 1. upstream faster than aos by more than the noise", "",
          "| machine | experiment | buffer | split | kernel | upstream/aos | noise | kn | "
          "lines_pp aos -> upstream |", "|---|---|---|---|---|---|---|---|---|"]
    for key, res in res_all.items():
        noise, knoise = noise_all[key]
        for s in SPLITS:
            if "aos" not in res[s] or "upstream" not in res[s]:
                continue
            ra = res[s]["upstream"].sum() / res[s]["aos"].sum()
            if ra < 1 - noise:
                U.append(f"| {key[0]} | {key[1]} | {key[2]} | {SPLIT_LABEL[s]} | total | {ra:.3f} "
                         f"| {noise:.3f} | | |")
            for k, t in enumerate(TASKS):
                r = res[s]["upstream"][k] / res[s]["aos"][k]
                if r < 1 - noise:
                    U.append(f"| {key[0]} | {key[1]} | {key[2]} | {SPLIT_LABEL[s]} | {t} | {r:.3f} "
                             f"| {noise:.3f} | {knoise[k]:.3f}{' (within kn)' if r >= 1 - knoise[k] else ''} "
                             f"| {M['aos'][t]['lines_pp']:.2f} -> {M['upstream'][t]['lines_pp']:.2f} |")
    U += ["", "## 2. upstream fastest layout, or faster than other layouts by more than the noise "
          "(totals)", "",
          "| machine | experiment | buffer | split | upstream rel. to fastest | beats (ratio "
          "other/upstream, code the other runs) |", "|---|---|---|---|---|---|"]
    for key, res in res_all.items():
        noise, _ = noise_all[key]
        for s in SPLITS:
            if "upstream" not in res[s]:
                continue
            tu = res[s]["upstream"].sum()
            best = min(res[s][l].sum() for l in res[s])
            beaten = []
            for l in LAYOUTS:
                if l == "upstream" or l not in res[s]:
                    continue
                r = res[s][l].sum() / tu
                if r > 1 + noise:
                    beaten.append(f"{l} {r:.2f} ({SPLIT_LABEL[eff[l][s]]})")
            if tu / best < 1 + noise or len(beaten) >= 3:
                U.append(f"| {key[0]} | {key[1]} | {key[2]} | {SPLIT_LABEL[s]} "
                         f"(runs {SPLIT_LABEL[eff['upstream'][s]]}) | {tu / best:.3f} | "
                         + "; ".join(beaten) + " |")
    U += ["", "## 3. aos vs upstream field placement (lines_pp per kernel)", "",
          "| kernel | aos n_bytes | aos lines_pp | upstream lines_pp | aos arrays/lines | "
          "upstream lines |", "|---|---|---|---|---|---|"]
    for t in TASKS:
        def where(l):
            return ", ".join(f"{n}@{info[l][n]['off']}" for n in M[l][t]["fields"])
        U.append(f"| {t} | {M['aos'][t]['n_bytes']} | {M['aos'][t]['lines_pp']:.2f} | "
                 f"{M['upstream'][t]['lines_pp']:.2f} | {where('aos')} | {where('upstream')} |")
    U.append("")
    U.append(f"struct part size: aos {info['aos']['h']['stride']} B, upstream "
             f"{info['upstream']['h']['stride']} B, random-order "
             f"{info['random-order']['h']['stride']} B.")
    f = os.path.join(outdir, "upstream.md")
    open(f, "w").write("\n".join(U) + "\n")
    print("written", f)


if __name__ == "__main__":
    main()
