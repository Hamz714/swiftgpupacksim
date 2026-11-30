#!/usr/bin/env python3
"""
Combined summary of the synthetic-kernel runs (dine2): EAGLE25 vs Gresho256,
floats vs doubles, the soa cliff, a rules table, and a test of the rules on
the real kernels.

Inputs: synth_<EXP>.csv of both experiments; the turn-34 cache-line model
(kernel_model.csv: useful bytes per particle of every real kernel) and the
turn-33 best-split matrices (dine2_index_<EXP>_<buf>-buffers_matrix.csv).

Definitions
- r(split, n) = t(split, n) / t(by-particle, n), same type/layout/buffer/direction.
- noise per experiment and direction: 95th percentile of |ratio - 1| of the
  identical-code pairs with n >= 4 (n < 4 pairs separately). plot_synth.py
  uses the max; here the 95th percentile, because the Gresho CSV comes from two
  jobs and one cross-job pair (10.7 %) would otherwise set the threshold.
- winner(n): fastest distinct code at n; "bp" when no split beats by-particle
  by more than the noise.
- crossover of a split: first n from which it beats by-particle by more than
  the noise at that n and at the next measured n (two in a row, to skip
  single-point flips).
- soa cliff onset: first n where t(soa)/t(soastag) (unpack, by-particle) > 1.5.
- real kernels: n_eq = useful bytes per particle / 4 (float equivalents; pack
  density 44 B -> 11, gradient 72 -> 18, force 78 -> 20, unpack density 33 -> 8,
  gradient 13 -> 3, force 22 -> 6); real layouts mapped to synthetic ones:
  aos/upstream/random-order -> wide, soa -> soa (same allocation),
  pack-* layouts -> compact. Splits compared as classes: by-particle,
  by-element, grouped (synthetic groups of 4/8/16; real by-type, by-struct,
  by-struct-and-type). A real best split marked '~' counts as by-particle.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
from matplotlib import pyplot as plt
from matplotlib import ticker

matplotlib.use("Agg")
from plotting_utils import mymplparams, mydpi  # noqa: E402

matplotlib.rcParams.update(mymplparams)

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--eagle", required=True)
ap.add_argument("--gresho", required=True)
ap.add_argument("--kernel-model", required=True)
ap.add_argument("--bestsplit-dir", required=True)
ap.add_argument("-o", "--outdir", default=".")
ap.add_argument("--no-tex", action="store_true")

SPLITS = ["be", "k4", "k8", "k16"]
CLASS = {"bp": "by-particle", "be": "by-element", "k4": "grouped", "k8": "grouped",
         "k16": "grouped", "none": "by-particle", "by-particle": "by-particle",
         "by-element": "by-element", "by-type": "grouped", "by-struct": "grouped",
         "by-struct-and-type": "grouped"}
LAYMAP = {"aos": "wide", "upstream": "wide", "random-order": "wide", "soa": "soa"}
SNAME = {"be": "by-element", "k4": "groups of 4", "k8": "groups of 8", "k16": "groups of 16"}
KERNELS = ["pack/density", "pack/gradient", "pack/force", "unpack/density",
           "unpack/gradient", "unpack/force"]


def load(f):
    df = pd.read_csv(f, comment="#", keep_default_na=False)
    return df[df["type"] != "null"].copy()


def noise(df, d):
    base = df[df["split"] == "bp"].set_index(["type", "layout", "buffer", "n"])[f"{d}_ms"]
    out = {"small": [], "big": []}
    for _, r in df[df["same_as"] == "bp"].iterrows():
        k = (r["type"], r["layout"], r["buffer"], r["n"])
        if k in base.index:
            out["small" if r["n"] < 4 else "big"].append(abs(r[f"{d}_ms"] / base[k] - 1))
    # 95th percentile (not the max: the Gresho file spans two jobs, and a single cross-job
    # outlier would set the threshold, see synth_summary.md)
    return (np.quantile(out["small"], 0.95) if out["small"] else 0.0), \
        (np.quantile(out["big"], 0.95) if out["big"] else 0.0)


def ratios(df, t, d, lay, buf):
    """DataFrame index n, columns splits: r = t(split)/t(bp); NaN for identical code"""
    q = df[(df["type"] == t) & (df["layout"] == lay) & (df["buffer"] == buf)]
    p = q[q["same_as"] == ""].pivot_table(index="n", columns="split", values=f"{d}_ms")
    if "bp" not in p:
        return None
    return p.div(p["bp"], axis=0)


def winner(r, n, thr):
    row = r.loc[n].drop("bp").dropna()
    if row.empty or row.min() > 1 - thr:
        return "bp", 1.0
    return row.idxmin(), row.min()


def crossover(r, s, nz):
    if s not in r:
        return None
    ns = [n for n in r.index if np.isfinite(r.loc[n, s])]
    for a, b in zip(ns, ns[1:]):
        ta = nz[0] if a < 4 else nz[1]
        tb = nz[0] if b < 4 else nz[1]
        if r.loc[a, s] < 1 - ta and r.loc[b, s] < 1 - tb:
            return a
    return None


def cliff_onset(df, t):
    out = {}
    for buf in ["aos", "soa"]:
        q = df[(df["type"] == t) & (df["buffer"] == buf) & (df["split"] == "bp")]
        a = q[q["layout"] == "soa"].set_index("n")["unpack_ms"]
        b = q[q["layout"] == "soastag"].set_index("n")["unpack_ms"]
        rr = (a / b).dropna()
        on = [n for n in rr.index if rr[n] > 1.5]
        last_ok = [n for n in rr.index if rr[n] <= 1.5 and (not on or n < on[0])]
        out[buf] = (on[0] if on else None, max(last_ok) if last_ok else None, rr.max(), rr)
    return out


def main():
    a = ap.parse_args()
    if a.no_tex:
        matplotlib.rcParams["text.usetex"] = False
    os.makedirs(a.outdir, exist_ok=True)
    E, G = load(a.eagle), load(a.gresho)
    data = {"EAGLE25": E, "Gresho256": G}
    nz = {(e, d): noise(df, d) for e, df in data.items() for d in ["pack", "unpack"]}
    L = ["# Synthetic kernels on dine2: combined summary (EAGLE25_64threads, Gresho256_64threads)", "",
         "r = t(split)/t(by-particle). Noise (95th percentile of |ratio-1| of identical-code pairs, n < 4 / n >= 4): "
         + "; ".join(f"{e} {d} {v[0] * 100:.1f} / {v[1] * 100:.1f} %" for (e, d), v in nz.items()), ""]

    # ---- 1. EAGLE vs Gresho (floats): winners at the EAGLE n values, crossovers
    L += ["## 1. EAGLE25 vs Gresho256 (floats)", "",
          "Winner class at the n measured in both (EAGLE n set); crossover = first n from which a "
          "split beats by-particle beyond the noise (two measured n in a row).", "",
          "| dir | layout | buffer | same winner class | EAGLE crossovers | Gresho crossovers |",
          "|---|---|---|---|---|---|"]
    agree_tot = n_tot = 0
    for d in ["pack", "unpack"]:
        for lay in ["wide", "compact", "soa", "soastag"]:
            for buf in ["aos", "soa"]:
                re_, rg = ratios(E, "float", d, lay, buf), ratios(G, "float", d, lay, buf)
                if re_ is None or rg is None:
                    continue
                common = [n for n in re_.index if n in rg.index]
                ag = 0
                for n in common:
                    we = winner(re_, n, nz[("EAGLE25", d)][n >= 4])[0]
                    wg = winner(rg, n, nz[("Gresho256", d)][n >= 4])[0]
                    ag += CLASS[we] == CLASS[wg]
                agree_tot += ag
                n_tot += len(common)
                ce = ", ".join(f"{s} {crossover(re_, s, nz[('EAGLE25', d)])}" for s in SPLITS)
                cg = ", ".join(f"{s} {crossover(rg, s, nz[('Gresho256', d)])}" for s in SPLITS)
                L.append(f"| {d} | {lay} | {buf} | {ag}/{len(common)} | {ce} | {cg} |")
    L += ["", f"Winner class agrees in {agree_tot}/{n_tot} (n, configuration) points.", ""]
    for e, df in data.items():
        co = cliff_onset(df, "float")
        for buf, (on, ok, mx, _) in co.items():
            L.append(f"- soa cliff {e} float, {buf} buffer: onset n = {on} (last n without: {ok}), "
                     f"max soa/soastag {mx:.2f}")
    L.append("")

    # ---- 2. floats vs doubles (Gresho)
    L += ["## 2. Floats vs doubles (Gresho256)", "",
          "If bytes decide, a double crossover sits at half the float n. Crossovers (first n, "
          "two in a row) in fields and in bytes:", "",
          "| dir | layout | buffer | split | float n (bytes) | double n (bytes) | ratio n_f / n_d |",
          "|---|---|---|---|---|---|---|"]
    rat = []
    for d in ["pack", "unpack"]:
        for lay in ["wide", "compact", "soa", "soastag"]:
            for buf in ["aos", "soa"]:
                rf, rd = ratios(G, "float", d, lay, buf), ratios(G, "double", d, lay, buf)
                if rf is None or rd is None:
                    continue
                for s in SPLITS:
                    cf = crossover(rf, s, nz[("Gresho256", d)])
                    cd = crossover(rd, s, nz[("Gresho256", d)])
                    if cf is None and cd is None:
                        continue
                    q = f"{cf / cd:.2f}" if cf and cd else "-"
                    if cf and cd:
                        rat.append(cf / cd)
                    L.append(f"| {d} | {lay} | {buf} | {s} | {cf} ({cf * 4 if cf else '-'} B) | "
                             f"{cd} ({cd * 8 if cd else '-'} B) | {q} |")
    if rat:
        L += ["", f"n_float / n_double over {len(rat)} crossovers present in both: median "
              f"{np.median(rat):.2f}, range {min(rat):.2f}-{max(rat):.2f} (2 = same bytes, 1 = same "
              "number of fields).", ""]
    cf, cd = cliff_onset(G, "float"), cliff_onset(G, "double")
    for buf in ["aos", "soa"]:
        L.append(f"- soa cliff, {buf} buffer: floats onset n = {cf[buf][0]} (last without "
                 f"{cf[buf][1]}), doubles onset n = {cd[buf][0]} (last without {cd[buf][1]}); "
                 f"max ratio {cf[buf][2]:.2f} / {cd[buf][2]:.2f}")
    L.append("")
    # figure: cliff floats vs doubles (by count), and be/bp float vs double vs bytes
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
    for t, mk in [("float", "o"), ("double", "s")]:
        for buf, ls in [("aos", "-"), ("soa", "--")]:
            rr = cliff_onset(G, t)[buf][3]
            axes[0].plot(rr.index, rr.values, marker=mk, ms=3, ls=ls,
                         label=f"{t}, {'AoS' if buf == 'aos' else 'SoA'} buffer")
    axes[0].axhline(1.5, color="k", lw=0.7, ls=":", label="1.5: cliff onset threshold")
    axes[0].set_xlabel("n (number of particle arrays)")
    axes[0].set_ylabel("unpack t(soa) / t(soastag), by-particle")
    axes[0].set_yscale("log")
    # plain numbers on the log axis (2, 3, 4, ... instead of 4 x 10^0)
    axes[0].yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    axes[0].yaxis.set_minor_formatter(ticker.FormatStrFormatter("%g"))
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, which="both")
    axes[0].set_title("Gresho256: soa cliff vs number of arrays", fontsize=10)
    for t, mk, es in [("float", "o", 4), ("double", "s", 8)]:
        for (d, lay, buf, s), col in [(("pack", "soa", "soa", "be"), "C0"),
                                      (("unpack", "soastag", "soa", "be"), "C1"),
                                      (("pack", "compact", "soa", "k4"), "C2"),
                                      (("pack", "wide", "soa", "be"), "C3")]:
            r = ratios(G, t, d, lay, buf)
            if r is None or s not in r:
                continue
            axes[1].plot(r.index * es, r[s], marker=mk, ms=3, color=col,
                         ls="-" if t == "float" else "--",
                         label=f"{d}, {lay} particles, SoA buffer, {SNAME[s]} ({t})")
    for x in (64, 128):
        axes[1].axvline(x, color="k", lw=0.7, ls=":",
                        label="64 B and 128 B (1 and 2 cache lines)" if x == 64 else None)
    axes[1].axhline(1, color="k", lw=0.7)
    axes[1].set_xlabel("bytes moved per particle (n x element size)")
    axes[1].set_ylabel("t(split) / t(by-particle)")
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axes[1].grid(alpha=0.3)
    axes[1].set_title("Gresho256: floats (solid) vs doubles (dashed) over bytes", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, "synth_summary_float_double.png"), dpi=mydpi // 2,
                bbox_inches="tight")
    plt.close(fig)

    # ---- 3. real kernels vs the synthetic winner at their n_eq
    km = pd.read_csv(a.kernel_model)
    L += ["## 3. Real kernels (turn-33 best split, dine2) vs the synthetic winner at their size", "",
          "Synthetic winner (same experiment, float, nearest measured n to n_eq = bytes/4; class "
          "by-particle when no split beats it beyond the noise) vs the real best split class "
          "('~' counts as by-particle).", "",
          "| experiment | buffer | layout | kernel | n_eq | synth layout | synth winner (r) | real best | agree |",
          "|---|---|---|---|---|---|---|---|---|"]
    tot = agr = 0
    per = {}
    # stricter check: per-kernel noise of each case (turn-33 matrix .md)
    clear_tot = clear_agr = split_said = split_said_noise = bp_said_clear = 0
    KSHORT = {"pack/density": "pack d", "pack/gradient": "pack g", "pack/force": "pack f",
              "unpack/density": "unpack d", "unpack/gradient": "unpack g", "unpack/force": "unpack f"}
    for e, df in data.items():
        for buf in ["aos", "soa"]:
            f = os.path.join(a.bestsplit_dir, f"dine2_index_{e}_64threads_{buf}-buffers_matrix.csv")
            mat = pd.read_csv(f)
            kn = {}
            for line in open(f.replace(".csv", ".md")):
                if line.startswith("Per-kernel noise"):
                    for k_, ks in KSHORT.items():
                        kn[k_] = float(line.split(ks + " ")[1].split(",")[0])
            for _, row in mat.iterrows():
                lay = row["layout"]
                slay = LAYMAP.get(lay, "compact")
                for k in KERNELS:
                    d = k.split("/")[0]
                    nb = km[(km["layout"] == lay) & (km["kernel"] == k)]["n_bytes"].iloc[0]
                    neq = max(1, int(round(nb / 4)))
                    r = ratios(df, "float", d, slay, buf)
                    nn = min(r.index, key=lambda x: (abs(x - neq), x))
                    w, rv = winner(r, nn, nz[(e, d)][nn >= 4])
                    cell = str(row[k])
                    real = cell.split()[0]
                    real_cls = "by-particle" if cell.endswith("~") else CLASS[real]
                    ok = CLASS[w] == real_cls
                    tot += 1
                    agr += ok
                    real_r = float(cell.split()[1].rstrip("~"))
                    clear = real != "by-particle" and real_r < 1 - kn[k]
                    if clear:
                        clear_tot += 1
                        clear_agr += CLASS[w] == CLASS[real]
                        bp_said_clear += w == "bp"
                    if w != "bp":
                        split_said += 1
                        split_said_noise += (real == "by-particle" or real_r >= 1 - kn[k])
                    key = (e, buf, d)
                    per.setdefault(key, [0, 0])
                    per[key][0] += ok
                    per[key][1] += 1
                    L.append(f"| {e} | {buf} | {lay} | {k} | {neq} | {slay} n={nn} | {w} ({rv:.2f}) | "
                             f"{cell} | {'yes' if ok else 'no'} |")
    L += ["", f"**Agreement: {agr}/{tot}** split classes. By experiment/buffer/direction: "
          + "; ".join(f"{e} {b} {d} {v[0]}/{v[1]}" for (e, b, d), v in per.items()), "",
          "Stricter check (per-kernel noise of each case from the turn-33 matrices): cells where the "
          f"real best split beats by-particle by more than that kernel's noise: {clear_tot}; the rule "
          f"predicts the class of that winner in **{clear_agr}/{clear_tot}** (in {bp_said_clear} of them it "
          f"says by-particle). Cells where the rule says 'split' (synthetic winner not by-particle): "
          f"{split_said}; in **{split_said_noise}** of them by-particle is within the per-kernel noise of the "
          "real best (no real gain).", ""]
    print(f"STRICT clear {clear_agr}/{clear_tot} (rule says bp in {bp_said_clear}); "
          f"split said {split_said}, bp within noise {split_said_noise}")
    with open(os.path.join(a.outdir, "synth_summary_data.md"), "w") as fp:
        fp.write("\n".join(L) + "\n")
    print("\n".join(L[:3]))
    print(f"real-kernel agreement {agr}/{tot}")


if __name__ == "__main__":
    main()
