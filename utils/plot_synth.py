#!/usr/bin/env python3
"""
Plots and tables for the synthetic pack/unpack kernels (swiftgpupacksim_synth).

Input: one CSV per experiment (synth_<EXP>.csv, one row per configuration).
For every experiment, type (float/double), direction (pack/unpack) and buffer
layout:
  <exp>_<type>_<dir>_<buf>-buffer_per_field.png  time / n vs n, panels = particle layouts
  <exp>_<type>_<dir>_<buf>-buffer_abs.png        time vs n
one line per loop split; identical-code points (k >= n, and n = 1) as open
markers; dotted vertical lines at the 64-byte cache-line boundaries (16 and 32
floats, 8 and 16 doubles).

crossovers.md / crossovers.csv: winning split at each n among the distinct
codes (identical-code duplicates are not candidates), margin to the runner-up
(t2/t1 - 1), the n values where the winner changes ("~" if the margin is within
the noise), and for every split the first n from which it beats by-particle by
more than the noise.

Noise per experiment: max |t(split)/t(bp) - 1| over the identical-code pairs
(same code compiled twice), separately for pack and unpack; the median is
reported too.

soa_cliff.png / soa_cliff.md: unpack (and pack) time vs n for soa and soastag
particles, by-particle and by-element, and the soa/soastag ratio.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
from matplotlib import pyplot as plt

matplotlib.use("Agg")
from plotting_utils import mymplparams, mydpi, markers  # noqa: E402

matplotlib.rcParams.update(mymplparams)

SPLITS = ["bp", "k16", "k8", "k4", "be"]
SPLIT_LABEL = {"bp": "by-particle", "be": "by-element", "k4": "groups of 4",
               "k8": "groups of 8", "k16": "groups of 16"}
LAYOUTS = ["wide", "compact", "soa", "soastag"]
BUFFERS = ["aos", "soa"]
DIRS = ["pack", "unpack"]
LINE_FIELDS = {"float": [16, 32], "double": [8, 16]}
COLORS = {s: plt.get_cmap("tab10")(i) for i, s in enumerate(SPLITS)}
BUF_LABEL = {"aos": "AoS buffer", "soa": "SoA buffer"}
MSIZE = [9, 7, 5.5, 4, 3]

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("csv", nargs="+", help="synth_<EXP>.csv files")
parser.add_argument("-o", "--outdir", default=".")
parser.add_argument("-l", "--label", default="dine2")
parser.add_argument("--no-tex", action="store_true")


def load(fname):
    meta = {}
    with open(fname) as fp:
        for line in fp:
            if line.startswith("# ") and ":" in line:
                k, v = line[2:].split(":", 1)
                meta[k.strip()] = v.strip()
    df = pd.read_csv(fname, comment="#")
    df["same_as"] = df["same_as"].fillna("")
    exp = os.path.basename(meta.get("data", fname).rstrip("/"))
    return exp, meta, df


def check(df, exp, meta):
    msgs = []
    expected = int(meta.get("configurations", -1))
    key = ["type", "layout", "buffer", "split", "n"]
    dup = df.duplicated(key).sum()
    num = df[["pack_ms", "unpack_ms", "pack_d_ms", "pack_g_ms", "pack_f_ms", "unpack_d_ms",
              "unpack_g_ms", "unpack_f_ms"]]
    bad = (~np.isfinite(num.to_numpy())).sum() + (num.to_numpy() <= 0).sum()
    ro = df["run_order"].duplicated().sum()
    msgs.append(f"{exp}: {len(df)} rows (expected {expected}), {dup} duplicate configurations, "
                f"{ro} duplicate run_order, {bad} non-finite or non-positive times, "
                f"run_order range {df['run_order'].min()}-{df['run_order'].max()}")
    return msgs, dup == 0 and bad == 0 and ro == 0 and len(df) == expected


def noise(df):
    """per direction: list of |ratio - 1| of identical-code pairs"""
    out = {}
    base = df[df["split"] == "bp"].set_index(["type", "layout", "buffer", "n"])
    for d in DIRS:
        r = []
        for _, row in df[df["same_as"] == "bp"].iterrows():
            k = (row["type"], row["layout"], row["buffer"], row["n"])
            if k not in base.index:
                continue  # reference not measured (incomplete file)
            r.append((row["n"], abs(row[f"{d}_ms"] / base.loc[k, f"{d}_ms"] - 1)))
        out[d] = np.array([x for _, x in r])
        out[d + "_n"] = np.array([n for n, _ in r])
    return out


def plot_family(df, exp, t, d, buf, per_field, title, fname):
    fig, axes = plt.subplots(1, len(LAYOUTS), figsize=(18, 4.8), sharex=True)
    sub = df[(df["type"] == t) & (df["buffer"] == buf)]
    for a, lay in enumerate(LAYOUTS):
        ax = axes[a]
        s2 = sub[sub["layout"] == lay]
        for i, s in enumerate(SPLITS):
            q = s2[s2["split"] == s].sort_values("n")
            if q.empty:
                continue
            y = q[f"{d}_ms"] / 1e3 / (q["n"] if per_field else 1)
            # marker size shrinks along SPLITS, later splits drawn on top: points that
            # coincide stay visible as nested markers
            ms = MSIZE[i % len(MSIZE)]
            same = q["same_as"] != ""
            ax.plot(q["n"], y, color=COLORS[s], lw=1.2, zorder=2 + i)
            # filled markers: distinct code; open markers: same code as by-particle
            ax.plot(q["n"][~same], y[~same], color=COLORS[s], linestyle="none",
                    marker=markers[i % len(markers)], markersize=ms, zorder=2 + i)
            ax.plot([], [], color=COLORS[s], marker=markers[i % len(markers)], markersize=ms,
                    lw=1.2, label=SPLIT_LABEL[s])
            ax.plot(q["n"][same], y[same], linestyle="none", marker=markers[i % len(markers)],
                    markersize=ms + 2, markerfacecolor="none", markeredgecolor=COLORS[s],
                    markeredgewidth=1.5,
                    zorder=2 + i)
        for xl in LINE_FIELDS[t]:
            ax.axvline(xl + 0.5, color="k", lw=0.8, ls=":")
        ax.set_title(lay, fontsize=12)
        ax.set_xlabel("n (moved fields)")
        ax.grid(alpha=0.3)
        if per_field:
            ax.set_ylim(bottom=0)
    fs = matplotlib.rcParams["ytick.labelsize"]
    axes[0].set_ylabel("time per field, summed over threads [s]" if per_field
                       else "time, summed over threads [s]", fontsize=fs)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=len(SPLITS), fontsize=fs,
               loc="lower center", bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(title + f"\n{d}, {BUF_LABEL[buf]}; open markers: same code as by-particle "
                 f"(noise); dotted: 64 B line boundaries ({LINE_FIELDS[t][0]}, "
                 f"{LINE_FIELDS[t][1]} {t}s)", fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(fname, dpi=mydpi // 2, bbox_inches="tight")
    plt.close(fig)


def crossovers(df, exp, nz):
    rows, md = [], []
    for t in sorted(df["type"].unique(), key=lambda x: x != "float"):
        for d in DIRS:
            # noise threshold by n: identical-code pairs with n < 4 (shortest times,
            # largest relative noise) and n >= 4 separately
            small, big = nz[d][nz[d + "_n"] < 4], nz[d][nz[d + "_n"] >= 4]
            thr_small = small.max() if len(small) else nz[d].max()
            thr_big = big.max() if len(big) else nz[d].max()
            for lay in LAYOUTS:
                for buf in BUFFERS:
                    q = df[(df["type"] == t) & (df["layout"] == lay) & (df["buffer"] == buf)]
                    if q.empty:
                        continue
                    ns = sorted(q["n"].unique())
                    prev, seq, changes = None, [], []
                    first_win = {s: None for s in SPLITS if s != "bp"}
                    for n in ns:
                        thr = thr_small if n < 4 else thr_big
                        c = q[(q["n"] == n) & (q["same_as"] == "")]
                        c = c.sort_values(f"{d}_ms")
                        if c.empty:
                            continue
                        w, tw = c.iloc[0]["split"], c.iloc[0][f"{d}_ms"]
                        if len(c) > 1:
                            ru, tr = c.iloc[1]["split"], c.iloc[1][f"{d}_ms"]
                            margin = tr / tw - 1
                        else:
                            ru, margin = "", np.nan
                        cb = c[c["split"] == "bp"][f"{d}_ms"]
                        tb = cb.iloc[0] if len(cb) else np.nan
                        for s in first_win:
                            cs = c[c["split"] == s]
                            if first_win[s] is None and len(cs) and \
                                    cs[f"{d}_ms"].iloc[0] < tb * (1 - thr):
                                first_win[s] = n
                        changed = prev is not None and w != prev
                        tilde = bool(margin <= thr) if np.isfinite(margin) else False
                        rows.append(dict(experiment=exp, type=t, direction=d, layout=lay,
                                         buffer=buf, n=n, winner=w, runner_up=ru,
                                         margin=round(margin, 4) if np.isfinite(margin) else "",
                                         changed=int(changed), within_noise=int(tilde),
                                         winner_over_bp=round(tw / tb, 4) if np.isfinite(tb) else ""))
                        if changed:
                            changes.append(f"n={n}: {SPLIT_LABEL[prev]} -> {SPLIT_LABEL[w]} "
                                           f"({margin * 100:.1f}%{'~' if tilde else ''})")
                        if seq and seq[-1][0] == w:
                            seq[-1][2] = n
                        else:
                            seq.append([w, n, n])
                        prev = w
                    runs = ", ".join(f"{SPLIT_LABEL[w]} {a}" + (f"-{b}" if b != a else "")
                                     for w, a, b in seq)
                    fw = ", ".join(f"{SPLIT_LABEL[s]} {first_win[s] if first_win[s] else '-'}"
                                   for s in first_win)
                    md.append(f"| {t} | {d} | {lay} | {buf} | {runs} | "
                              f"{'; '.join(changes) if changes else '-'} | {fw} |")
    return rows, md


def plot_cliff(dfs, fname):
    exps = list(dfs)
    fig, axes = plt.subplots(2, len(exps), figsize=(6.5 * len(exps), 8), squeeze=False)
    for c, exp in enumerate(exps):
        df = dfs[exp]
        for r, d in enumerate(["unpack", "pack"]):
            ax = axes[r, c]
            # colour: split and buffer; soa: solid line, filled markers;
            # soastag: dashed line, open markers
            for lay, ls, fill in [("soa", "-", True), ("soastag", "--", False)]:
                for s, mk in [("bp", "o"), ("be", "s")]:
                    for buf in ["soa", "aos"]:
                        col = {("bp", "soa"): "C0", ("bp", "aos"): "C3",
                               ("be", "soa"): "C2", ("be", "aos"): "C1"}[(s, buf)]
                        q = df[(df["type"] == "float") & (df["layout"] == lay) &
                               (df["split"] == s) & (df["buffer"] == buf)].sort_values("n")
                        ax.plot(q["n"], q[f"{d}_ms"] / 1e3, ls=ls, marker=mk,
                                markersize=4 if fill else 5, color=col,
                                markerfacecolor=col if fill else "white", markeredgecolor=col,
                                label=f"{lay} particles, {SPLIT_LABEL[s]}, {BUF_LABEL[buf]}")
            for i, xl in enumerate(LINE_FIELDS["float"]):
                ax.axvline(xl + 0.5, color="k", lw=0.8, ls=":",
                           label="64 B cache-line boundaries (16 and 32 floats)" if i == 0 else None)
            ax.set_yscale("log")
            ax.set_title(f"{exp}: {d}, float", fontsize=11)
            ax.set_xlabel("n (moved fields = particle arrays)")
            ax.set_ylabel("time [s] (summed over threads)")
            ax.grid(alpha=0.3, which="both")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("soa particle arrays all at the same page offset (soa: solid, filled markers) vs "
                 "shifted by j x 64 B (soastag: dashed, open markers)", fontsize=11)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.legend(h, lab, ncol=3, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(fname, dpi=mydpi // 2, bbox_inches="tight")
    plt.close(fig)


def cliff_table(dfs):
    L = ["# soa cliff: soa / soastag time ratio (float)", "",
         "Same kernels, particle arrays at the same page offset (soa) or shifted by j x 64 B "
         "(soastag).", ""]
    for exp, df in dfs.items():
        for d in DIRS:
            for buf in BUFFERS:
                L.append(f"## {exp}, {d}, {buf} buffer")
                L.append("")
                L.append("| n | " + " | ".join(SPLIT_LABEL[s] for s in SPLITS) + " |")
                L.append("|" + "---|" * (len(SPLITS) + 1))
                q = df[(df["type"] == "float") & (df["buffer"] == buf)]
                for n in sorted(q["n"].unique()):
                    cells = []
                    for s in SPLITS:
                        a = q[(q["layout"] == "soa") & (q["split"] == s) & (q["n"] == n)]
                        b = q[(q["layout"] == "soastag") & (q["split"] == s) & (q["n"] == n)]
                        cells.append(f"{a[f'{d}_ms'].iloc[0] / b[f'{d}_ms'].iloc[0]:.2f}"
                                     if len(a) and len(b) else "")
                    L.append(f"| {n} | " + " | ".join(cells) + " |")
                L.append("")
    return L


def main():
    args = parser.parse_args()
    if args.no_tex:
        matplotlib.rcParams["text.usetex"] = False
    os.makedirs(args.outdir, exist_ok=True)
    dfs, metas, report, allrows = {}, {}, [], []
    md = ["# Synthetic kernels: winning loop split per n", "",
          "Candidates at each n: the distinct codes only (k >= n is the by-particle code; at n = 1 "
          "all splits are the same code). margin = t(runner-up)/t(winner) - 1; '~' = margin within "
          "the noise. 'first n beating by-particle' = smallest n where that split is faster than "
          "by-particle by more than the noise. Noise threshold: max |ratio-1| of the identical-code "
          "pairs with n < 4 for n < 4, and of those with n >= 4 for n >= 4.", ""]
    for f in args.csv:
        exp, meta, df = load(f)
        dfs[exp], metas[exp] = df, meta
        msgs, ok = check(df, exp, meta)
        report += msgs
        nz = noise(df)
        md.append(f"## {exp}")
        md.append("")
        for d in DIRS:
            big = nz[d][nz[d + "_n"] >= 4]
            md.append(f"- noise {d}: max {nz[d].max() * 100:.1f}%, median "
                      f"{np.median(nz[d]) * 100:.1f}% ({len(nz[d])} identical-code pairs); "
                      f"n >= 4: max {big.max() * 100:.1f}%, median {np.median(big) * 100:.1f}% "
                      f"({len(big)} pairs)")
        md += ["", "| type | dir | layout | buffer | winner by n | changes (margin) | "
               "first n beating by-particle |", "|---|---|---|---|---|---|---|"]
        rows, m = crossovers(df, exp, nz)
        allrows += rows
        md += m + [""]
        commit = meta.get("commit", "")
        for t in sorted(df["type"].unique()):
            for d in DIRS:
                for buf in BUFFERS:
                    title = (f"{args.label}, {exp}, {t}, synthetic kernels, "
                             f"{meta.get('nr_threads', '?')} threads, {meta.get('nr_steps', '?')} steps")
                    for pf in (True, False):
                        fn = os.path.join(args.outdir, f"{exp}_{t}_{d}_{buf}-buffer_"
                                          f"{'per_field' if pf else 'abs'}.png")
                        plot_family(df, exp, t, d, buf, pf, title, fn)
        del commit
    pd.DataFrame(allrows).to_csv(os.path.join(args.outdir, "crossovers.csv"), index=False)
    with open(os.path.join(args.outdir, "crossovers.md"), "w") as fp:
        fp.write("\n".join(md) + "\n")
    plot_cliff(dfs, os.path.join(args.outdir, "soa_cliff.png"))
    with open(os.path.join(args.outdir, "soa_cliff.md"), "w") as fp:
        fp.write("\n".join(cliff_table(dfs)) + "\n")
    with open(os.path.join(args.outdir, "csv_check.txt"), "w") as fp:
        fp.write("\n".join(report) + "\n")
    print("\n".join(report))
    print("written to", args.outdir)


if __name__ == "__main__":
    main()
