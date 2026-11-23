#!/usr/bin/env python3

import os
import argparse
import matplotlib
from matplotlib import pyplot as plt
import numpy as np

matplotlib.use("Agg")

from resultdata import ResultData
from plotting_utils import (
    get_result_fname,
    LOOP_SPLITS,
    LOOP_SPLIT_LABELS,
    mymplparams,
    mydpi,
    markers,
    linestyles,
)

matplotlib.rcParams.update(mymplparams)

parser = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter,
    description="""
GPU transfer buffer layouts, one buffer layout at a time (global-var access).

Within each buffer layout and loop split, every particle layout is compared
with the FASTEST particle layout for that split and buffer (total pack+unpack
time), so the best is 1.0 and the others show how much is lost.

Reads <prefix>_buffer-<aos|soa>/<EXPERIMENT>_<N>threads_global-var_<split>_noflush/results_<layout>.csv

For each experiment and buffer layout, writes to <outdir>:
  <name>_<experiment>_<buffer>-buffers_best.{png,pdf}
      rows: loop splits; left: per-task time / time of the fastest layout's
      task; right: total time / total of the fastest layout (fastest marked)
  <name>_<experiment>_<buffer>-buffers_task_share.{png,pdf}
      share of each task in the total time for representative configurations
  <name>_<experiment>_<buffer>-buffers_summary.txt
      per split: fastest layout, its time, ratio of every layout to it;
      task shares of the representative configurations
""",
)
parser.add_argument("prefix", help="results prefix, e.g. <RESULTS>/dine2_index")
parser.add_argument(
    "-e",
    "--experiments",
    nargs="+",
    default=["EAGLE25_64threads", "Gresho256_64threads"],
    help="experiments as <EXPERIMENT>_<NTHREADS>threads",
)
parser.add_argument("-o", "--outdir", default=".", help="output directory")
parser.add_argument(
    "-n", "--name", default=None, help="output file prefix (default: basename of prefix)"
)
parser.add_argument("-l", "--label", default=None, help="machine label for titles")
parser.add_argument("--png", action="store_true", help="write .png instead of .pdf")
parser.add_argument("--no-tex", action="store_true", help="don't use LaTeX")

LAYOUTS = [
    "soa",
    "aos",
    "upstream",
    "random-order",
    "pack-gradient",
    "pack-gradient-type",
    "pack-force",
    "pack-force-type",
    "pack-shared",
    "pack-shared-type",
]
BUFFERS = ["soa", "aos"]
TASK_LABELS = [
    "pack/density",
    "pack/gradient",
    "pack/force",
    "unpack/density",
    "unpack/gradient",
    "unpack/force",
]
PART_ACCESS = "global-var"
OTHER_VARIANT = "noflush"


def read_buffer(prefix, buffer, experiment, nthreads):
    """results[split][layout] = timings (ms) in TASK_LABELS order"""
    bufdir = f"{prefix}_buffer-{buffer}"
    results = {}
    for split in LOOP_SPLITS:
        results[split] = {}
        for layout in LAYOUTS:
            try:
                fname = get_result_fname(
                    bufdir, experiment, nthreads, PART_ACCESS, split, OTHER_VARIANT, layout
                )
            except FileNotFoundError:
                continue
            if not os.path.exists(fname):
                print(f"WARNING: missing {fname}")
                continue
            res = ResultData(fname)
            assert list(res.tasks) == TASK_LABELS, res.tasks
            results[split][layout] = np.array(res.timings, dtype=float)
    return results


def fastest(results_split):
    return min(results_split, key=lambda l: results_split[l].sum())


def representative(results):
    """(split, layout) pairs for the task-share breakdown"""
    reps = []
    for split in ["none", "by-element"]:
        if split not in results or not results[split]:
            continue
        for layout in ["soa", "aos", fastest(results[split])]:
            if layout in results[split] and (split, layout) not in reps:
                reps.append((split, layout))
    allcfg = [(s, l) for s in results for l in results[s]]
    best = min(allcfg, key=lambda c: results[c[0]][c[1]].sum())
    worst = max(allcfg, key=lambda c: results[c[0]][c[1]].sum())
    for c in (best, worst):
        if c not in reps:
            reps.append(c)
    return reps, best, worst


def plot_best(results, title, fname):
    splits = [s for s in LOOP_SPLITS if results.get(s)]
    fig, axes = plt.subplots(
        len(splits), 2, figsize=(14, 3.2 * len(splits)),
        gridspec_kw={"width_ratios": [3, 2]}, squeeze=False,
    )
    x = np.arange(len(TASK_LABELS))
    for r, split in enumerate(splits):
        res = results[split]
        best = fastest(res)
        ref_tasks = res[best]
        ref_total = res[best].sum()
        axl, axr = axes[r]
        for i, layout in enumerate(LAYOUTS):
            if layout not in res:
                continue
            lw = 2.5 if layout == best else 1.2
            axl.plot(
                x, res[layout] / ref_tasks, label=layout, marker=markers[i % len(markers)],
                linestyle=linestyles[i % len(linestyles)], lw=lw, alpha=0.85,
            )
        axl.axhline(1.0, color="k", lw=0.8, ls="--")
        axl.set_xticks(x)
        axl.set_xticklabels(TASK_LABELS if r == len(splits) - 1 else [], rotation=30, ha="right")
        axl.set_ylabel(f"{dict(zip(LOOP_SPLITS, LOOP_SPLIT_LABELS)).get(split, split)}\n" + r"$t / t_{\rm fastest}$")
        axl.grid(alpha=0.3)

        order = sorted(res, key=lambda l: res[l].sum())
        ratios = [res[l].sum() / ref_total for l in order]
        colors = ["tab:green" if l == best else "tab:gray" for l in order]
        axr.barh(np.arange(len(order)), ratios, color=colors)
        axr.set_yticks(np.arange(len(order)))
        axr.set_yticklabels(order, fontsize=9)
        axr.invert_yaxis()
        axr.axvline(1.0, color="k", lw=0.8, ls="--")
        for k, v in enumerate(ratios):
            axr.text(v, k, f" {v:.2f}", va="center", fontsize=8)
        axr.set_xlim(0, max(ratios) * 1.18)
        axr.set_title(
            f"fastest: {best} ({ref_total / 1e3:.1f} s total)", fontsize=10
        )
        if r == len(splits) - 1:
            axr.set_xlabel(r"total time / total of fastest layout")
    axes[0][0].legend(ncol=5, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.05))
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    fig.savefig(fname, dpi=mydpi, bbox_inches="tight")
    plt.close(fig)
    print("written", fname)


def plot_shares(results, title, fname):
    reps, best, worst = representative(results)
    shares = np.array([results[s][l] / results[s][l].sum() for s, l in reps])
    totals = [results[s][l].sum() / 1e3 for s, l in reps]
    labels = []
    for (s, l), t in zip(reps, totals):
        tag = " [fastest]" if (s, l) == best else (" [slowest]" if (s, l) == worst else "")
        labels.append(f"{l}, {s}{tag}\n{t:.0f} s")
    fig, ax = plt.subplots(figsize=(11, 0.65 * len(reps) + 1.5))
    left = np.zeros(len(reps))
    cmap = plt.get_cmap("tab10")
    for k, task in enumerate(TASK_LABELS):
        ax.barh(np.arange(len(reps)), shares[:, k], left=left, color=cmap(k), label=task)
        for j in range(len(reps)):
            if shares[j, k] > 0.02:
                ax.text(left[j] + shares[j, k] / 2, j, f"{100 * shares[j, k]:.0f}%",
                        ha="center", va="center", fontsize=7, color="white")
        left += shares[:, k]
    ax.set_yticks(np.arange(len(reps)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of total pack+unpack time")
    ax.legend(ncol=6, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title(title, pad=28)
    fig.tight_layout()
    fig.savefig(fname, dpi=mydpi, bbox_inches="tight")
    plt.close(fig)
    print("written", fname)


def write_summary(results, header, fname):
    lines = [f"# {header}",
             "# per split: fastest particle layout (total pack+unpack time), and",
             "# ratio = total(layout) / total(fastest), same split and buffer layout", ""]
    for split in LOOP_SPLITS:
        res = results.get(split)
        if not res:
            continue
        best = fastest(res)
        ref = res[best].sum()
        order = sorted(res, key=lambda l: res[l].sum())
        lines.append(f"{split}: fastest {best}, {ref / 1e3:.1f} s "
                     f"({len(res)} layouts)")
        for l in order:
            mark = "  <- fastest" if l == best else ""
            lines.append(f"    {l:20s} {res[l].sum() / 1e3:10.1f} s   ratio {res[l].sum() / ref:6.3f}{mark}")
        lines.append("")
    lines.append("# ratio table (rows: splits, columns: layouts)")
    lines.append(f"{'split':20s}" + "".join(f"{l:>20s}" for l in LAYOUTS))
    for split in LOOP_SPLITS:
        res = results.get(split)
        if not res:
            continue
        ref = res[fastest(res)].sum()
        lines.append(f"{split:20s}" + "".join(
            f"{res[l].sum() / ref:20.3f}" if l in res else f"{'-':>20s}" for l in LAYOUTS))
    lines.append("")
    reps, best, worst = representative(results)
    lines.append("# task shares of the total time [%] for representative configurations")
    lines.append(f"{'layout, split':36s}{'total[s]':>10s}" + "".join(f"{t:>17s}" for t in TASK_LABELS))
    for s, l in reps:
        t = results[s][l]
        tag = " (fastest)" if (s, l) == best else (" (slowest)" if (s, l) == worst else "")
        lines.append(f"{(l + ', ' + s + tag):36s}{t.sum() / 1e3:10.1f}" + "".join(
            f"{100 * v / t.sum():17.1f}" for v in t))
    with open(fname, "w") as fp:
        fp.write("\n".join(lines) + "\n")
    print("written", fname)


if __name__ == "__main__":
    args = parser.parse_args()
    if args.no_tex:
        matplotlib.rcParams["text.usetex"] = False
    os.makedirs(args.outdir, exist_ok=True)
    name = args.name or os.path.basename(args.prefix.rstrip("/"))
    label = args.label or name
    ext = "png" if args.png else "pdf"
    for exp in args.experiments:
        experiment, nthreads_str = exp.rsplit("_", 1)
        nthreads = int(nthreads_str[: -len("threads")])
        for buffer in BUFFERS:
            results = read_buffer(args.prefix, buffer, experiment, nthreads)
            n = sum(len(v) for v in results.values())
            if n == 0:
                print(f"no results for {exp} {buffer} buffers")
                continue
            title = f"{label}, {experiment}, {nthreads} threads, {buffer.upper()} buffers ({n} runs)"
            base = os.path.join(args.outdir, f"{name}_{exp}_{buffer}-buffers")
            plot_best(results, title, f"{base}_best.{ext}")
            plot_shares(results, title, f"{base}_task_share.{ext}")
            write_summary(results, title, f"{base}_summary.txt")
