"""Figures and LaTeX tables for Section 6 of the CAM paper (from results_full*, results_full2)."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap

OUT = os.environ.get("CAM_FIGDIR", "paper_outputs/img")
os.makedirs(OUT, exist_ok=True)
TAB = os.environ.get("CAM_TABDIR", "paper_outputs/tables")
os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "serif"})

NAME = {"CAM-4": "CAM", "CAM": "CAM-2", "B&R mixture": "BR-mix", "U-bet(fixed)": "U-bet",
        "cpm-Lepage": "CPM-Lepage", "OKC": "OKC", "Li-NAC": "Li-NAC", "cpm-CvM": "CPM-CvM", "MixturePower": "MixturePower",
        "Power(fixed)": "Power(fixed)", "Oracle": "Oracle", "GaussianCUSUM": "Gaussian CUSUM"}
MAIN = ["CAM", "CAM-2", "BR-mix", "CPM-Lepage", "CPM-CvM", "OKC"]
COL = {"CAM": "#1f5fa8", "CAM-2": "#8fb3d9", "BR-mix": "#7a7a7a", "U-bet": "#b0b0b0",
       "CPM-Lepage": "#c26a1d", "OKC": "#4f8f4f", "Gaussian CUSUM": "#a23b3b", "Li-NAC": "#8e5ea2", "CPM-CvM": "#e0a85a"}
MK = {"CAM": "o", "CAM-2": "o", "BR-mix": "s", "U-bet": "v", "CPM-Lepage": "D", "OKC": "^", "Gaussian CUSUM": "x", "Li-NAC": "P", "CPM-CvM": "d"}
DISTS = ["Normal", "Gamma(k=2)", "Exponential", "Gumbel(max)"]
DLAB = {"Normal": "Normal", "Gamma(k=2)": "Gamma(2)", "Exponential": "Exponential", "Gumbel(max)": "Gumbel"}
CHANGES = ["shift +0.5sd", "shift +1sd", "shift +2sd", "scale x1.5", "scale x0.6", "outliers 20% x3"]
CLAB = {"shift +0.5sd": "shift +0.5 sd", "shift +1sd": "shift +1 sd", "shift +2sd": "shift +2 sd",
        "scale x1.5": "scale ×1.5", "scale x0.6": "scale ×0.6", "outliers 20% x3": "20% outliers"}


def load(path, n):
    d = pd.read_csv(path)
    d["method"] = d.method.map(NAME)
    d["n_burn"] = n
    return d


USE_LI = False   # Li (2021) results kept in results_li/ but excluded from the paper
li = pd.read_csv("results_li/delays_all.csv") if os.path.exists("results_li/delays_all.csv") else pd.DataFrame(columns=["method"]); li["method"] = "Li-NAC"
if not USE_LI:
    li = li.iloc[0:0]
cvm = pd.read_csv("results_cvm/delays_all.csv"); cvm["method"] = "CPM-CvM"
li = pd.concat([li, cvm], ignore_index=True)
main = {n: pd.concat([load(f, n), li[li.n_burn == n].assign(n_burn=n)], ignore_index=True)
        for n, f in [(400, "results_full_n400/delays_all.csv"), (800, "results_full/delays_all.csv")]}


def ratio_table(d):
    t = d[d.method.isin(MAIN)].pivot_table(index=["distribution", "change"], columns="method", values="trunc_delay")[MAIN]
    return t, t.div(t.min(axis=1), axis=0)


# ---------------------------------------------------------------- Fig: in-control calibration
ic = pd.read_csv("results_full2/incontrol_arl.csv")
ic["method"] = ic.method.map(NAME)
ic["ratio"] = ic.realised_ARL / ic.nominal_ARL
okc = pd.read_csv("results_full/calibration_check.csv")
okc = okc[okc.method.str.startswith("OKC")].copy()
okc["distribution"] = okc.method.str.extract(r"\[(.*)\]")[0]
target = json.load(open("results_full/calibration.json"))["target"]
okc["ratio"] = okc.ARL_with_analytic_threshold / target
fig, ax = plt.subplots(figsize=(6.2, 2.6))
series = [("CAM", ic[ic.method == "CAM"]), ("CPM-Lepage", ic[ic.method == "CPM-Lepage"]),
          ("Gaussian CUSUM", ic[ic.method == "Gaussian CUSUM"]), ("OKC", okc)]
off = {"CAM": -0.21, "CPM-Lepage": -0.07, "Gaussian CUSUM": 0.07, "OKC": 0.21}
for name, d in series:
    d = d.set_index("distribution").loc[DISTS]
    x = np.arange(4) + off[name]
    lab = name + (" (analytic threshold)" if name == "OKC" else "")
    ax.scatter(x, d.ratio, color=COL[name], marker=MK[name], s=32, label=lab, zorder=3)
    if "ci95" in d:
        ax.errorbar(x, d.ratio, yerr=d.ci95 / 200, fmt="none", ecolor=COL[name], lw=0.8, zorder=2)
ax.axhline(1, color="k", lw=0.8, ls="--")
ax.set_xticks(range(4), [DLAB[d] for d in DISTS])
ax.set_ylabel("realised / target ARL")
ax.set_ylim(0.3, 1.15)
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_incontrol.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig: robustness heatmap (n = 800 and 400)
cmap = LinearSegmentedColormap.from_list("r", ["#ffffff", "#f3d9a4", "#d9822b", "#8c2d04"])
fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0))
fig.subplots_adjust(hspace=0.55)
for ax, n in zip(axes, [800, 400]):
    _, r = ratio_table(main[n])
    cols = [(c, d) for c in CHANGES for d in DISTS]
    M = np.array([[r.loc[(d, c), m] for (c, d) in cols] for m in MAIN])
    im = ax.imshow(M, cmap=cmap, norm=LogNorm(1, 60), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=5.6,
                    color="white" if v > 8 else "black")
    ax.set_yticks(range(len(MAIN)), MAIN)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xticks(range(len(cols)), [DLAB[d][:4] for (c, d) in cols], fontsize=5.5, rotation=90)
    for k in range(1, 6):
        ax.axvline(4 * k - 0.5, color="k", lw=0.6)
    for k, c in enumerate(CHANGES):
        ax.text(4 * k + 1.5, -0.9, CLAB[c], ha="center", va="bottom", fontsize=7)
    ax.set_ylabel(f"n = {n}", fontsize=8, rotation=0, labelpad=0)
    ax.yaxis.set_label_coords(-0.13, 1.08)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
cb.set_label("delay / fastest method in the scenario")
cb.set_ticks([1, 2, 5, 10, 20, 50], labels=["1", "2", "5", "10", "20", "50"])
fig.savefig(f"{OUT}/fig_robustness_heatmap.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig: worst case and geometric mean
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
for ax, stat, title in zip(axes, ["worst", "geo"], ["worst case over 24 scenarios", "geometric mean over 24 scenarios"]):
    for k, n in enumerate([400, 800]):
        _, r = ratio_table(main[n])
        v = r.max() if stat == "worst" else np.exp(np.log(r).mean())
        y = np.arange(len(MAIN)) + (0.18 if n == 400 else -0.18)
        ax.barh(y, v[MAIN].values - 1, left=1, height=0.34,
                color=[COL[m] for m in MAIN], alpha=0.55 if n == 400 else 1.0,
                label=f"n = {n}")
        for yy, val in zip(y, v[MAIN].values):
            ax.text(val * 1.06, yy, f"{val:.2f}" if val < 10 else f"{val:.0f}", va="center", fontsize=6.5)
    ax.set_xscale("log"); ax.set_xlim(1, 150 if stat == "worst" else 12)
    ax.set_xticks([1, 2, 5, 10, 50] if stat == "worst" else [1, 2, 5, 10], ["1", "2", "5", "10", "50"][: 5 if stat == "worst" else 4])
    ax.set_title(title, fontsize=8)
    ax.axvline(1, color="k", lw=0.8)
axes[0].set_yticks(range(len(MAIN)), MAIN); axes[0].invert_yaxis()
axes[0].text(0.98, 0.97, "upper bar: n = 800\nlower bar: n = 400", transform=axes[0].transAxes, ha="right", va="top", fontsize=6.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_robustness_summary.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig: burn-in sensitivity
bb = pd.read_csv("results_full2/burnin_all.csv"); bb["method"] = bb.method.map(NAME)
bb = pd.concat([bb, li[li.n_burn < 400]], ignore_index=True)
BMETH = ["CAM", "CAM-2", "BR-mix", "CPM-Lepage", "CPM-CvM", "OKC"]
full800 = main[800][main[800].method.isin(BMETH)]
full400 = main[400][main[400].method.isin(BMETH)]
allb = pd.concat([bb[bb.n_burn < 400], full400.assign(n_burn=400), full800.assign(n_burn=800)])
panels = [("Normal", "shift +0.5sd"), ("Exponential", "shift +0.5sd"), ("Normal", "scale x1.5"),
          ("Normal", "scale x0.6"), ("Normal", "outliers 20% x3"), ("Exponential", "outliers 20% x3")]
fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.0))
for ax, (d, c) in zip(axes.ravel(), panels):
    for m in BMETH:
        s = allb[(allb.distribution == d) & (allb.change == c) & (allb.method == m)].sort_values("n_burn")
        ax.plot(s.n_burn, s.trunc_delay, marker=MK[m], ms=3.5, color=COL[m], lw=2.0 if m == "CAM" else 1.0, label=m)
    ax.set_xscale("log"); ax.set_xticks([100, 200, 400, 800], ["100", "200", "400", "800"])
    ax.minorticks_off()
    ax.set_yscale("log")
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    from matplotlib.ticker import LogLocator
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(ScalarFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(f"{DLAB[d]}, {CLAB[c]}", fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("burn-in size n")
for ax in axes[:, 0]:
    ax.set_ylabel("detection delay")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f"{OUT}/fig_burnin.pdf"); plt.close(fig)

# ---------------------------------------------------------------- LaTeX tables
def fmt(v):
    return f"{v:.1f}" if v < 100 else f"{v:.0f}"


def cell_table(n, fname):
    d = main[n]
    meth = ["CAM", "CAM-2", "BR-mix", "MixturePower", "Power(fixed)", "U-bet", "CPM-Lepage", "CPM-CvM", "OKC", "Oracle"]
    t = d.pivot_table(index=["distribution", "change"], columns="method", values="trunc_delay")[meth]
    miss = d.pivot_table(index=["distribution", "change"], columns="method", values="P_miss")[meth]
    lines = []
    for dist in DISTS:
        for c in CHANGES:
            row = t.loc[(dist, c)]
            best = row.drop("Oracle").min()
            cells = []
            for mm in meth:
                v = row[mm]
                if np.isnan(v):
                    cells.append("--"); continue
                s = fmt(v)
                if mm != "Oracle" and v == best:
                    s = r"\textbf{" + s + "}"
                if mm != "Oracle" and miss.loc[(dist, c), mm] > 0.05:
                    s += r"$^\dagger$"
                cells.append(s)
            lines.append(f"{DLAB[dist]} & {CLAB[c].replace('×', r'$\times$').replace('%', r'\%')} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    open(f"{TAB}/{fname}", "w").write("\n".join(lines[:-1]) + "\n")


cell_table(800, "cells_n800.tex")
cell_table(400, "cells_n400.tex")

# representative scenarios (main text)
rep = [("Exponential", "shift +0.5sd"), ("Normal", "shift +0.5sd"), ("Normal", "shift +2sd"),
       ("Normal", "scale x1.5"), ("Normal", "scale x0.6"), ("Normal", "outliers 20% x3")]
lines = []
for d, c in rep:
    cells = []
    for n in [400, 800]:
        t, _ = ratio_table(main[n])
        row = t.loc[(d, c)]
        four = ["CAM", "BR-mix", "CPM-Lepage", "CPM-CvM", "OKC"]
        best4 = row[four].min()
        cells += [(r"\textbf{" + fmt(row[m]) + "}") if row[m] == best4 else fmt(row[m]) for m in four]
    lines.append(f"{DLAB[d]}, {CLAB[c].replace('×', r'$\times$').replace('%', r'\%')} & " + " & ".join(cells) + r" \\")
open(f"{TAB}/representative.tex", "w").write("\n".join(lines) + "\n")

# oracle comparison: delay / oracle, mean over the 4 distributions, per shift size
lines = []
for c in ["shift +0.5sd", "shift +1sd", "shift +2sd"]:
    cells = []
    for n in [400, 800]:
        d = main[n]
        t = d[d.change == c].pivot_table(index="distribution", columns="method", values="trunc_delay")
        r = t.div(t["Oracle"], axis=0).mean()
        cells += [f"{r[m]:.2f}" for m in ["CAM", "BR-mix", "CPM-Lepage", "CPM-CvM", "OKC"]]
    lines.append(f"{CLAB[c]} & " + " & ".join(cells) + r" \\")
open(f"{TAB}/oracle.tex", "w").write("\n".join(lines) + "\n")

# late changepoints (appendix)
late = pd.read_csv("results_full2/late_all.csv"); late["method"] = late.method.map(NAME)
lt = late.pivot_table(index=["distribution", "change", "nu"], columns="method", values="trunc_delay")[["CAM", "CAM-2", "BR-mix", "CPM-Lepage", "OKC"]]
lines = []
for (d, c), g in lt.groupby(level=[0, 1]):
    for (_, _, nu), row in g.iterrows():
        lines.append(f"{DLAB[d]}, {CLAB[c].replace('×', r'$\times$').replace('%', r'\%')} & {nu} & " + " & ".join(fmt(v) for v in row.values) + r" \\")
    lines.append(r"\addlinespace")
open(f"{TAB}/late.tex", "w").write("\n".join(lines[:-1]) + "\n")

# summary numbers for the text
summ = {}
for n in [400, 800]:
    _, r = ratio_table(main[n])
    summ[n] = dict(worst=r.max().round(2).to_dict(), geo=np.exp(np.log(r).mean()).round(2).to_dict(),
                   wins=(r == 1).sum().to_dict())
json.dump(summ, open(f"{TAB}/summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
