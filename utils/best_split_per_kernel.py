#!/usr/bin/env python3

import os
import re
import csv
import argparse
import matplotlib
from matplotlib import pyplot as plt
import numpy as np

matplotlib.use("Agg")

# same CSV loading, per-task times, identical-code table and styles as the
# paper-style plots, so the 6 kernel times sum exactly to their "total"
from plot_buffer_layouts_paperstyle import (read_buffer, noise_pairs, series_style, SPLITS,
                                            SPLIT_LABEL, LAYOUTS, TASKS, REF_LAYOUT, REF_SPLIT,
                                            SAME_CODE)
from plotting_utils import mydpi

parser = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter,
    description="""
Best loop split per kernel (pack/unpack x density/gradient/force) for each
particle layout, global-var access, one buffer layout at a time.

The particle layout is one choice for all kernels; the loop split may differ
per kernel. Identical-code splits (see src/gpu_part_pack_functions.h) are not
candidates: only the canonical split's own measurement is used, so a minimum
is never taken over two runs of the same code.

  best split(layout, kernel) = argmin over the distinct splits of t(layout, split, kernel)
  best_total(layout)         = sum of the 6 best kernel times
  best layout                = argmin best_total

A choice is marked "~" when |t(best)/t(by-particle) - 1| <= noise, with noise
= max |ratio-1| of the identical-code pairs (ratio of totals) of the same
machine/experiment/buffer, as in plot_buffer_layouts_paperstyle.py.

Reads <prefix>_buffer-<aos|soa>/<EXP>_<N>threads_global-var_<split>_noflush/results_<layout>.csv
Writes <outdir>/<name>_<exp>_<buffer>-buffers_{best_total.png,per_kernel.png,matrix.md,matrix.csv}
and <outdir>/<machine>_bestsplit_summary.md
""",
)
parser.add_argument("prefix", help="results prefix, e.g. <RESULTS>/dine2_index")
parser.add_argument("-e", "--experiments", nargs="+",
                    default=["EAGLE25_64threads", "Gresho256_64threads"])
parser.add_argument("-o", "--outdir", default=".")
parser.add_argument("-n", "--name", default=None, help="output prefix (default: basename of prefix)")
parser.add_argument("-m", "--machine", default=None, help="machine name for the summary file")
parser.add_argument("-l", "--label", default=None, help="machine label for titles")
parser.add_argument("-p", "--paperstyle-dir", default=None,
                    help="directory with the paper-style _summary.txt files to check the "
                         "by-particle totals against")
parser.add_argument("--no-tex", action="store_true")

# x order of the per-kernel plot
SPLIT_ORDER = ["none", "by-type", "by-struct", "by-struct-and-type", "by-element"]
KERNEL_SHORT = {"pack/density": "pack d", "pack/gradient": "pack g", "pack/force": "pack f",
                "unpack/density": "unpack d", "unpack/gradient": "unpack g",
                "unpack/force": "unpack f"}
NTOP = 3
BUF_LABEL = {"aos": "AoS buffers", "soa": "SoA buffers"}
OPEN_MARKER_NOTE = ("open markers: splits that compile to identical code (aos/upstream/random-order: "
                    "by-struct = by-particle, by-struct-and-type = by-type; soa: by-struct and "
                    "by-struct-and-type = by-element)")


def candidates(layout):
    """distinct-code splits for this layout (canonical ones only)"""
    return [s for s in SPLITS if (layout, s) not in SAME_CODE]


def analyse(res):
    """per layout: best split, time and ratio to by-particle per kernel; best_total"""
    pairs = noise_pairs(res)
    noise = max(abs(p[3] - 1) for p in pairs) if pairs else float("nan")
    # per-kernel noise from the same pairs (information only)
    knoise = []
    for l, s, o, _ in pairs:
        knoise.append(np.abs(res[s][l] / res[o][l] - 1))
    knoise = np.max(knoise, axis=0) if knoise else np.full(len(TASKS), np.nan)
    out = {}
    for l in LAYOUTS:
        if not all(l in res[s] for s in candidates(l)):
            print(f"WARNING: {l}: not all candidate splits present, skipped")
            continue
        bp = res["none"][l]
        best = []
        for k in range(len(TASKS)):
            s = min(candidates(l), key=lambda c: res[c][l][k])
            t = res[s][l][k]
            r = t / bp[k]
            best.append(dict(split=s, t=t, ratio=r,
                             tilde=(s != "none" and abs(r - 1) <= noise)))
        out[l] = dict(best=best, best_total=sum(b["t"] for b in best), bp_total=bp.sum())
    return out, noise, knoise


def cell(b):
    return f"{SPLIT_LABEL[b['split']]} {b['ratio']:.2f}{'~' if b['tilde'] else ''}"


def plot_best_total(res, an, noise, title, fname):
    ref = res[REF_SPLIT][REF_LAYOUT].sum()
    ls = [l for l in LAYOUTS if l in an]
    x = np.arange(len(ls))
    yb = [an[l]["best_total"] / ref for l in ls]
    yp = [an[l]["bp_total"] / ref for l in ls]
    st = series_style(0)
    fig, ax = plt.subplots(figsize=(12, 5))
    for xi, a, b in zip(x, yb, yp):
        ax.plot([xi, xi], [a, b], color="0.6", lw=1, zorder=1)
    ax.plot(x, yb, linestyle="none", marker="o", color=st["color"], markersize=9, zorder=3,
            label="sum over the 6 kernels, each at its best split")
    ax.plot(x, yp, linestyle="none", marker="o", markerfacecolor="white",
            markeredgecolor=st["color"], markersize=9, zorder=2, label="by-particle")
    ibest = int(np.argmin(yb))
    # layouts within the totals noise of the best one: no single winner
    ties = [ls[i] for i in range(len(ls)) if i != ibest and yb[i] <= yb[ibest] * (1 + noise)]
    pct = r"\%" if matplotlib.rcParams["text.usetex"] else "%"
    # LaTeX text rendering: "|" would print as a dash, "%" starts a comment
    bar = "$|$" if matplotlib.rcParams["text.usetex"] else "|"
    minus = "$-$" if matplotlib.rcParams["text.usetex"] else "-"
    ax.axhspan(yb[ibest], yb[ibest] * (1 + noise), color=st["color"], alpha=0.12, lw=0, zorder=0,
               label=f"best + noise ({noise * 100:.1f} {pct})")
    ax.annotate("best" + (" (tie)" if ties else ""), (x[ibest], yb[ibest]), textcoords="offset points",
                xytext=(-14, 0) if ibest >= len(ls) / 2 else (14, 0),
                ha="right" if ibest >= len(ls) / 2 else "left", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(ls, rotation=30, ha="right")
    ax.set_xlabel("particle memory layout")
    ax.set_ylabel("total time / ref (aos particles, by-particle)")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title(title + "\nreference: AoS particles, by-particle loop, same buffer layout; "
                 f"identical-code splits not used as candidates\nnoise {noise * 100:.1f} {pct} "
                 f"(largest {bar}ratio{minus}1{bar} between identical-code splits, totals); best: " + ls[ibest]
                 + ("; tie within noise: " + ", ".join(ties) if ties else ""),
                 fontsize=10, pad=40)
    fig.tight_layout()
    fig.savefig(fname, dpi=mydpi, bbox_inches="tight")
    plt.close(fig)
    print("written", fname)


def plot_per_kernel(res, an, title, fname):
    ref = res[REF_SPLIT][REF_LAYOUT]
    top = sorted(an, key=lambda l: an[l]["best_total"])[:NTOP]
    x = np.arange(len(SPLIT_ORDER))
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    for k, task in enumerate(TASKS):
        ax = axes[k // 3, k % 3]
        for i, l in enumerate(LAYOUTS):
            if l not in an:
                continue
            y = [res[s][l][k] / ref[k] if l in res[s] else np.nan for s in SPLIT_ORDER]
            st = series_style(i)
            if l in top:
                # widest for the best, narrower on top: coinciding lines stay visible
                r = top.index(l)
                st.update(alpha=1.0, linewidth=[5.0, 3.2, 1.6][r], zorder=3 + r)
            else:
                st.update(alpha=0.3, linewidth=1.0, zorder=2)
            line, = ax.plot(x, y, label=l + (" (top %d)" % NTOP if l in top else ""), **st)
            same = [j for j, s in enumerate(SPLIT_ORDER) if (l, s) in SAME_CODE]
            ax.plot([x[j] for j in same], [y[j] for j in same], linestyle="none",
                    marker=st["marker"], markerfacecolor="white",
                    markeredgecolor=line.get_color(), markersize=9, alpha=st["alpha"],
                    zorder=st["zorder"] + 1)
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        ax.set_title(task, fontsize=12)
        ax.grid(alpha=0.3)
        if k % 3 == 0:
            ax.set_ylabel("kernel time / ref (aos particles, by-particle)", fontsize=10)
        if k >= 3:
            ax.set_xticks(x)
            ax.set_xticklabels([SPLIT_LABEL[s] for s in SPLIT_ORDER], rotation=30, ha="right")
            ax.set_xlabel("loop split")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=5, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 0.82))
    fig.suptitle(title + "\nper kernel, reference: same kernel for AoS particles, by-particle "
                 f"loop, same buffer layout; thick: {NTOP} smallest best_total (widest line = smallest)"
                 "\n" + OPEN_MARKER_NOTE, fontsize=10, y=0.885, va="bottom")
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.12, top=0.79, wspace=0.18, hspace=0.15)
    fig.savefig(fname, dpi=mydpi, bbox_inches="tight")
    plt.close(fig)
    print("written", fname)


def write_matrix(res, an, noise, knoise, title, base):
    ref = res[REF_SPLIT][REF_LAYOUT].sum()
    order = sorted(an, key=lambda l: an[l]["best_total"])
    hdr = ["layout"] + TASKS + ["best_total/ref", "by-particle total/ref"]
    with open(base + "_matrix.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(hdr)
        for l in order:
            w.writerow([l] + [cell(b) for b in an[l]["best"]]
                       + [f"{an[l]['best_total'] / ref:.4f}", f"{an[l]['bp_total'] / ref:.4f}"])
    print("written", base + "_matrix.csv")
    L = [f"# {title}", "",
         "Cell: best split for the kernel and its time / same kernel by-particle (same layout). "
         f"`~` = within noise of by-particle (|ratio-1| <= {noise:.4f}, max over the "
         "identical-code pairs, ratio of totals). Identical-code splits are not candidates. "
         "ref = total(AoS particles, by-particle), same buffer layout. Rows sorted by best_total.",
         "",
         "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for l in order:
        L.append(f"| {l} | " + " | ".join(cell(b) for b in an[l]["best"])
                 + f" | {an[l]['best_total'] / ref:.3f} | {an[l]['bp_total'] / ref:.3f} |")
    L += ["", "Per-kernel noise (max |ratio-1| of the same identical-code pairs, per kernel; "
          "information only, not used for `~`): "
          + ", ".join(f"{KERNEL_SHORT[t]} {n:.3f}" for t, n in zip(TASKS, knoise))]
    with open(base + "_matrix.md", "w") as fp:
        fp.write("\n".join(L) + "\n")
    print("written", base + "_matrix.md")


def check_paperstyle(res, pdir, pname, exp, buffer):
    """by-particle totals vs the totals in the paper-style summary (printed with 0.1 s)"""
    f = os.path.join(pdir, f"{pname}_{exp}_{buffer}-buffers_summary.txt")
    if not os.path.exists(f):
        print("WARNING: no paper-style summary", f)
        return float("nan")
    d = 0.0
    for line in open(f):
        m = re.match(r"by-particle\s+(\S+)\s+([\d.]+)\s", line)
        if m and m.group(1) in res["none"]:
            d = max(d, abs(res["none"][m.group(1)].sum() / 1e3 - float(m.group(2))))
    return d


if __name__ == "__main__":
    args = parser.parse_args()
    if args.no_tex:
        matplotlib.rcParams["text.usetex"] = False
    os.makedirs(args.outdir, exist_ok=True)
    name = args.name or os.path.basename(args.prefix.rstrip("/"))
    machine = args.machine or name.split("_")[0]
    label = args.label or name
    summ = {}
    for exp in args.experiments:
        experiment, nthr = exp.rsplit("_", 1)
        nthreads = int(nthr[: -len("threads")])
        for buffer in ["aos", "soa"]:
            res, commits = read_buffer(args.prefix, buffer, experiment, nthreads)
            n = sum(len(v) for v in res.values())
            if n == 0 or REF_LAYOUT not in res[REF_SPLIT]:
                print(f"skipping {exp} {buffer}: no results / no reference")
                continue
            # plot titles: no commit; the markdown tables keep it
            ptitle = f"{label}, {experiment}, {nthreads} threads, {BUF_LABEL[buffer]} ({n} runs)"
            title = (f"{label}, {experiment}, {nthreads} threads, {BUF_LABEL[buffer]}, "
                     f"commit {','.join(sorted(commits)) or 'unknown'} ({n} runs)")
            an, noise, knoise = analyse(res)
            # check: the 6 by-particle kernels sum to the paper-style total
            d_mem = max(abs(sum(res["none"][l][k] for k in range(len(TASKS)))
                            - res["none"][l].sum()) for l in an)
            d_txt = (check_paperstyle(res, args.paperstyle_dir, name, exp, buffer)
                     if args.paperstyle_dir else float("nan"))
            print(f"CHECK {machine} {exp} {buffer}: max |sum of 6 by-particle kernels - total| "
                  f"= {d_mem:.3g} ms; vs paper-style summary (0.1 s rounding) = {d_txt:.3g} s")
            base = os.path.join(args.outdir, f"{name}_{exp}_{buffer}-buffers")
            plot_best_total(res, an, noise, ptitle, f"{base}_best_total.png")
            plot_per_kernel(res, an, ptitle, f"{base}_per_kernel.png")
            write_matrix(res, an, noise, knoise, title, base)
            summ[(exp, buffer)] = dict(res=res, an=an, noise=noise, title=title,
                                       d_mem=d_mem, d_txt=d_txt)

    # machine summary
    L = [f"# {label}: best particle layout and loop split per kernel", "",
         "global-var access. Split may differ per kernel, layout is one choice for all 6 kernels. "
         "Identical-code splits are not candidates. ref = total(AoS particles, by-particle), "
         "same buffer layout. `~` = best split within noise of by-particle "
         "(max |ratio-1| of the identical-code pairs).", ""]
    for exp in args.experiments:
        for buffer in ["aos", "soa"]:
            if (exp, buffer) not in summ:
                continue
            S = summ[(exp, buffer)]
            res, an = S["res"], S["an"]
            ref = res[REF_SPLIT][REF_LAYOUT].sum()
            order = sorted(an, key=lambda l: an[l]["best_total"])
            bl = order[0]
            L += [f"## {exp}, {BUF_LABEL[buffer]}", "", f"`{S['title']}`", "",
                  f"- noise (max |ratio-1|, totals): {S['noise']:.4f}",
                  f"- check: max |sum of 6 by-particle kernels - total| = {S['d_mem']:.3g} ms; "
                  f"vs paper-style summary = {S['d_txt']:.3g} s (printed with 0.1 s)",
                  f"- **best layout: {bl}**, best_total/ref {an[bl]['best_total'] / ref:.3f} "
                  f"(by-particle/ref {an[bl]['bp_total'] / ref:.3f}); "
                  f"2nd {order[1]} {an[order[1]]['best_total'] / ref:.3f}, "
                  f"3rd {order[2]} {an[order[2]]['best_total'] / ref:.3f}",
                  "- best layout per kernel: "
                  + "; ".join(f"{t}: {cell(b)}" for t, b in zip(TASKS, an[bl]["best"])), "",
                  "Winning split per kernel, counted over the layouts (canonical splits; "
                  "in brackets: of which within noise `~`):", "",
                  "| kernel | " + " | ".join(SPLIT_LABEL[s] for s in SPLIT_ORDER) + " |",
                  "|" + "---|" * (len(SPLIT_ORDER) + 1)]
            for k, t in enumerate(TASKS):
                row = []
                for s in SPLIT_ORDER:
                    c = [an[l]["best"][k] for l in an if an[l]["best"][k]["split"] == s]
                    nt = sum(b["tilde"] for b in c)
                    row.append(f"{len(c)}" + (f" ({nt})" if nt else ""))
                L.append(f"| {t} | " + " | ".join(row) + " |")
            L.append("")
        # AoS vs SoA buffers
        if (exp, "aos") in summ and (exp, "soa") in summ:
            A, B = summ[(exp, "aos")]["an"], summ[(exp, "soa")]["an"]
            ba = min(A, key=lambda l: A[l]["best_total"])
            bb = min(B, key=lambda l: B[l]["best_total"])
            L += [f"## {exp}: AoS vs SoA buffers", "",
                  f"- best layout: AoS buffers {ba}, SoA buffers {bb} -> "
                  + ("**same**" if ba == bb else "**different**")]
            for l in sorted(set([ba, bb])):
                same = [A[l]["best"][k]["split"] == B[l]["best"][k]["split"]
                        for k in range(len(TASKS))]
                L.append(f"- {l}: per-kernel best split same in {sum(same)}/6 kernels; "
                         + "; ".join(f"{KERNEL_SHORT[t]}: "
                                     f"{SPLIT_LABEL[A[l]['best'][k]['split']]} / "
                                     f"{SPLIT_LABEL[B[l]['best'][k]['split']]}"
                                     for k, t in enumerate(TASKS))
                         + " (AoS / SoA buffers)")
            nsame = sum(A[l]["best"][k]["split"] == B[l]["best"][k]["split"]
                        for l in A if l in B for k in range(len(TASKS)))
            L += [f"- all layouts: same best split in {nsame}/{6 * len(set(A) & set(B))} "
                  "(layout, kernel) cells", ""]
    fname = os.path.join(args.outdir, f"{machine}_bestsplit_summary.md")
    with open(fname, "w") as fp:
        fp.write("\n".join(L) + "\n")
    print("written", fname)
