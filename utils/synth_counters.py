#!/usr/bin/env python3
"""
Hardware counters of the synthetic kernels (job_synth_counters_dine2.slm).

Inputs (one directory): timing_plain.csv (no counters), and for every group G
counters_G.csv (likwid-perfctr -m -o, CSV) + timing_G.csv (run_order ->
configuration; marker region cfg<run_order>).

Per configuration, the raw counter sums over all hardware threads (Raw STAT
"Sum"; events of the same name, e.g. CAS_COUNT_RD on every memory channel,
are added) minus the same sums of the `null` configuration (empty kernels,
same replay: locks, timers, calls) give the counts caused by the kernels.
A region covers the whole replay of a configuration, i.e. its pack AND unpack
kernels (the counters cannot separate them; the timers can).

Normalisation: per moved byte = per (event particles x n x element size),
where event particles = pack + unpack particles of the logs (header of the
timing CSV); bytes for line counters = count x 64.

  MEM: CAS_COUNT_RD/WR                    -> DRAM bytes per moved byte
  L3:  L2_LINES_IN_ALL, L2_LINES_OUT_*    -> L2<->L3 bytes per moved byte
  L2:  L1D_REPLACEMENT                    -> L1<->L2 bytes per moved byte
  CUSTOM: L1D_PEND_MISS_FB_FULL (cycles the L1 fill buffers were full),
          MEM_INST_RETIRED_SPLIT_LOADS, LD_BLOCKS_STORE_FORWARD,
          L1D_PEND_MISS_PENDING (sum of outstanding L1D misses per cycle)
          -> per moved field (= per particle x n)

Writes counters_table.{csv,md} and figures to --outdir.
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib
from matplotlib import pyplot as plt
from matplotlib import ticker

matplotlib.use("Agg")
from plotting_utils import mymplparams, mydpi  # noqa: E402

matplotlib.rcParams.update(mymplparams)

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("indir")
parser.add_argument("-o", "--outdir", default=None)
parser.add_argument("--no-tex", action="store_true")

GROUPS = ["MEM", "L3", "L2", "CUSTOM"]
KEY = ["type", "layout", "buffer", "split", "n"]
SPLIT_LABEL = {"bp": "by-particle", "be": "by-element", "k4": "groups of 4",
               "k8": "groups of 8", "k16": "groups of 16", "null": "null"}


def read_timing(fname):
    meta = {}
    with open(fname) as fp:
        for line in fp:
            if line.startswith("# ") and ":" in line:
                k, v = line[2:].split(":", 1)
                meta[k.strip()] = v.strip()
    # keep_default_na=False: the configuration "null" must stay a string
    df = pd.read_csv(fname, comment="#", keep_default_na=False)
    return meta, df


def read_counters(fname):
    """{region: {event: sum over hardware threads}} from the Raw STAT tables"""
    out, region, in_stat = {}, None, False
    with open(fname) as fp:
        for line in fp:
            f = line.rstrip("\n").split(",")
            if f[0] == "TABLE":
                m = re.match(r"Region (\S+)", f[1])
                region = m.group(1) if m else None
                in_stat = f[2].endswith("Raw STAT")
                continue
            if in_stat and region and f[0].endswith(" STAT") and len(f) > 2:
                ev = f[0][:-5]
                try:
                    v = float(f[2])
                except ValueError:
                    continue
                out.setdefault(region, {})
                out[region][ev] = out[region].get(ev, 0.0) + v
    return out


def main():
    a = parser.parse_args()
    if a.no_tex:
        matplotlib.rcParams["text.usetex"] = False
    outdir = a.outdir or a.indir
    os.makedirs(outdir, exist_ok=True)
    meta, plain = read_timing(os.path.join(a.indir, "timing_plain.csv"))
    parts = float(meta["event particles"])  # pack + unpack particles of one replay
    direction = meta.get("direction", "both")
    if direction in ("pack", "unpack"):
        parts /= 2  # one direction only (pack and unpack events have the same particles)
    df = plain[KEY + ["n_loops", "pack_ms", "unpack_ms", "elem_size"]].copy()
    df["time_s"] = (df["pack_ms"] + df["unpack_ms"]) / 1e3
    for g in GROUPS:
        cf, tf = (os.path.join(a.indir, f"counters_{g}.csv"),
                  os.path.join(a.indir, f"timing_{g}.csv"))
        if not (os.path.exists(cf) and os.path.getsize(cf) > 0 and os.path.exists(tf)):
            print("missing group", g)
            continue
        _, tg = read_timing(tf)
        cnt = read_counters(cf)
        rows = []
        for _, r in tg.iterrows():
            c = cnt.get(f"cfg{int(r['run_order']):04d}", {})
            d = {k: r[k] for k in KEY}
            d[f"{g}:time_s"] = (r["pack_ms"] + r["unpack_ms"]) / 1e3
            for ev, v in c.items():
                d[f"{g}:{ev}"] = v
            rows.append(d)
        df = df.merge(pd.DataFrame(rows), on=KEY, how="left")
    isnull = df["type"] == "null"
    base = df[isnull].iloc[0]
    k = df[~isnull].copy()
    moved = parts * k["n"] * k["elem_size"]          # bytes moved by pack + unpack
    fields = parts * k["n"]
    out = k[KEY + ["n_loops", "pack_ms", "unpack_ms", "time_s"]].copy()
    out["ns_per_field"] = k["time_s"] * 1e9 / fields

    def sub(col):
        return k[col] - base[col] if col in k else np.nan

    def has(*cols):
        return all(c in k for c in cols)

    if has("MEM:CAS_COUNT_RD", "MEM:CAS_COUNT_WR"):
        out["dram_B_per_B"] = (sub("MEM:CAS_COUNT_RD") + sub("MEM:CAS_COUNT_WR")) * 64 / moved
        out["dram_rd_B_per_B"] = sub("MEM:CAS_COUNT_RD") * 64 / moved
    if has("L3:L2_LINES_IN_ALL"):
        lout = sum(sub(c) for c in k.columns if c.startswith("L3:L2_LINES_OUT"))
        out["l2l3_in_B_per_B"] = sub("L3:L2_LINES_IN_ALL") * 64 / moved
        out["l2l3_B_per_B"] = (sub("L3:L2_LINES_IN_ALL") + lout) * 64 / moved
    if has("L2:L1D_REPLACEMENT"):
        out["l1l2_B_per_B"] = sub("L2:L1D_REPLACEMENT") * 64 / moved
    for ev, name in [("L1D_PEND_MISS_FB_FULL", "fb_full_cyc_per_field"),
                     ("MEM_INST_RETIRED_SPLIT_LOADS", "split_loads_per_field"),
                     ("LD_BLOCKS_STORE_FORWARD", "st_fwd_blocks_per_field"),
                     ("L1D_PEND_MISS_PENDING", "pending_miss_cyc_per_field")]:
        if has(f"CUSTOM:{ev}"):
            out[name] = sub(f"CUSTOM:{ev}") / fields
    if has("CUSTOM:INSTR_RETIRED_ANY"):
        out["instr_per_field"] = sub("CUSTOM:INSTR_RETIRED_ANY") / fields
    for g in GROUPS:
        if has(f"{g}:CPU_CLK_UNHALTED_CORE"):
            out["core_cyc_per_field"] = sub(f"{g}:CPU_CLK_UNHALTED_CORE") / fields
            break
    for g in GROUPS:  # timing perturbation by the counters
        if has(f"{g}:time_s"):
            out[f"time_{g}/plain"] = k[f"{g}:time_s"] / k["time_s"]
    out = out.sort_values(["layout", "buffer", "split", "n"])
    out.to_csv(os.path.join(outdir, "counters_table.csv"), index=False)
    cols = [c for c in out.columns if c not in ("type", "pack_ms", "unpack_ms")]
    L = ["# Synthetic kernels, dine2 EAGLE25_64threads: hardware counters per configuration "
         f"(direction: {direction})", "",
         f"Counts minus the null configuration; per moved byte = / ({parts:.4g} particles "
         f"({direction}) x n x 4 B); per field = / (particles x n). time_s = kernel time of the "
         "measured direction(s) summed over threads, plain run (the other direction runs an "
         "empty kernel when direction != both).", "",
         "baseline (null) per replay: " + ", ".join(
             f"{c.split(':', 1)[1]} {base[c]:.3g}" for c in df.columns
             if ":" in c and not c.endswith("time_s") and np.isfinite(base[c]) and base[c] > 0
             and any(x in c for x in ["CAS", "L2_LINES_IN", "L1D_REPL", "FB_FULL", "SPLIT",
                                      "STORE_FORWARD", "PENDING"])), "",
         "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in out.iterrows():
        L.append("| " + " | ".join(f"{r[c]:.3g}" if isinstance(r[c], float) else str(r[c])
                                   for c in cols) + " |")
    with open(os.path.join(outdir, "counters_table.md"), "w") as fp:
        fp.write("\n".join(L) + "\n")
    print("written", os.path.join(outdir, "counters_table.md"))
    run = {"pack": "pack only", "unpack": "unpack only"}.get(direction, "pack and unpack")
    problem = os.path.basename(meta.get("data", "").rstrip("/")) or "?"
    plots(out, outdir, f"dine2 synthetic kernels, {problem}, counter run: {run}")
    return out


METRICS = [("ns_per_field", "time [ns per field]"),
           ("dram_B_per_B", "DRAM B / moved B"),
           ("l2l3_B_per_B", "L2-L3 B / moved B"),
           ("l1l2_B_per_B", "L1-L2 B / moved B"),
           ("fb_full_cyc_per_field", "fill buffer full cyc / field"),
           ("pending_miss_cyc_per_field", "L1D pending-miss cycles / field"),
           ("instr_per_field", "instructions / field")]
# split loads and store-forward blocks are ~0 after the null subtraction (1e-8 to 1e-7 per
# field, some negative): kept in the tables, not plotted


BUF_LABEL = {"aos": "AoS buffer", "soa": "SoA buffer"}
LINE_LABEL = "64 B cache-line boundaries (16 and 32 floats)"


def plots(out, outdir, suptitle):
    mets = [m for m in METRICS if m[0] in out]
    # 1. per (layout, buffer) family: metric vs n, one line per split
    fams = [("compact", "soa"), ("soa", "soa"), ("wide", "aos")]
    # drop families measured at fewer than two n (nothing to plot against n)
    fams = [(l, b) for l, b in fams
            if out[(out["layout"] == l) & (out["buffer"] == b)]["n"].nunique() >= 2]
    fig, axes = plt.subplots(len(mets), len(fams), figsize=(5 * len(fams), 2.6 * len(mets)),
                             squeeze=False)
    for j, (lay, buf) in enumerate(fams):
        q = out[(out["layout"] == lay) & (out["buffer"] == buf)]
        for i, (m, lab) in enumerate(mets):
            ax = axes[i, j]
            for c, s in enumerate(["bp", "k4", "k16", "be"]):
                qs = q[q["split"] == s].sort_values("n")
                if len(qs):
                    ax.plot(qs["n"], qs[m], marker="o", ms=3, color=f"C{c}",
                            label=SPLIT_LABEL[s])
            for x in (16, 32):
                ax.axvline(x + 0.5, color="k", lw=0.7, ls=":",
                           label=LINE_LABEL if x == 16 else None)
            ax.grid(alpha=0.3)
            ax.set_xlim(0, 42)  # same x range and ticks in every column
            ax.set_xticks([0, 10, 20, 30, 40])
            if j == 0:
                ax.set_ylabel(lab, fontsize=11)
            if i == 0:
                ax.set_title(f"{lay} particles, {BUF_LABEL[buf]}", fontsize=12)
            if i == len(mets) - 1:
                ax.set_xlabel("n (moved fields)", fontsize=11)
    # one shared legend: splits and the dotted lines
    hl = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(lab, h)
    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.99))
    order = [SPLIT_LABEL[s] for s in ["bp", "k4", "k16", "be"]] + [LINE_LABEL]
    keys = [k for k in order if k in hl]
    fig.legend([hl[k] for k in keys], keys, ncol=len(keys), fontsize=10,
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(outdir, "counters_vs_n.png"), dpi=mydpi // 2, bbox_inches="tight")
    plt.close(fig)
    # 2. soa vs soastag ratios (cliff and the pack surprise)
    pairs = []
    for buf, s in [("aos", "bp"), ("soa", "k16")]:
        a_ = out[(out["layout"] == "soa") & (out["buffer"] == buf) & (out["split"] == s)]
        b_ = out[(out["layout"] == "soastag") & (out["buffer"] == buf) & (out["split"] == s)]
        mm = a_.merge(b_, on=["n"], suffixes=("_soa", "_stag"))
        for _, r in mm.iterrows():
            pairs.append((f"{BUF_LABEL[buf]}, {SPLIT_LABEL[s]}, n = {int(r['n'])}",
                          {m: r[f"{m}_soa"] / r[f"{m}_stag"] for m, _ in mets}))
    if pairs:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = np.arange(len(mets))
        for i, (lab, d) in enumerate(pairs):
            # ratios <= 0 (or undefined) cannot be shown on the log axis
            y = np.array([d[m] for m, _ in mets], dtype=float)
            y[~(y > 0)] = np.nan
            ax.plot(x, y, marker="o", label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in mets], rotation=30, ha="right", fontsize=10)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
        # plain minor labels; over more than a decade only at 2, 3 and 5 x 10^k (else overlap)
        lo, hi = ax.get_ylim()
        if hi / lo < 10:
            ax.yaxis.set_minor_formatter(ticker.FormatStrFormatter("%g"))
        else:
            ax.yaxis.set_minor_formatter(ticker.FuncFormatter(
                lambda v, _: "%g" % v if round(v / 10 ** np.floor(np.log10(v))) in (2, 3, 5)
                else ""))
        ax.tick_params(axis="y", which="major", labelsize=11)
        ax.tick_params(axis="y", which="minor", labelsize=10)
        ax.axhline(1, color="k", lw=0.8, ls="--")
        ax.set_ylabel("soa / soastag", fontsize=11)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        ax.set_title(suptitle + "\nsoa vs soastag particles: time and counters (ratio)",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "soa_vs_soastag_counters.png"), dpi=mydpi // 2,
                    bbox_inches="tight")
        plt.close(fig)
    # 3. time vs each counter over all configurations (which counter tracks time)
    ncol = 4 if len(mets) - 1 > 6 else 3
    nrow = -(-(len(mets) - 1) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.0 * nrow), squeeze=False)
    for ax in axes.flat[len(mets) - 1:]:
        ax.set_visible(False)
    for i, (m, lab) in enumerate(mets[1:]):
        ax = axes[i // ncol, i % ncol]
        for lay, mk in [("wide", "o"), ("compact", "s"), ("soa", "^"), ("soastag", "v")]:
            q = out[out["layout"] == lay]
            ax.plot(q[m], q["ns_per_field"], linestyle="none", marker=mk, ms=5, label=lay)
        r = out[["ns_per_field", m]].corr(method="spearman").iloc[0, 1]
        ax.set_title(f"{lab}\nSpearman {r:.2f}", fontsize=11)
        ax.set_xlabel(lab, fontsize=11)
        ax.grid(alpha=0.3)
        if i % ncol == 0:
            ax.set_ylabel("time [ns per field]", fontsize=11)
        if i == 0:
            ax.legend(fontsize=10, title="particles", title_fontsize=10)
    fig.suptitle(suptitle + "\ntime per field vs each counter, one point per configuration",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "time_vs_counters.png"), dpi=mydpi // 2, bbox_inches="tight")
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
