"""Figure and table for the delay-versus-threshold study (full6.py)."""
import os
import numpy as np, pandas as pd, matplotlib
FIG = os.environ.get("CAM_FIGDIR", "paper_outputs/img"); TAB = os.environ.get("CAM_TABDIR", "paper_outputs/tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "serif"})
d = pd.read_csv("results_gamma/gamma_all.csv")
METH = ["CAM", "CAM-2", "BR-mix", "Oracle"]
COL = {"CAM": "#1f5fa8", "CAM-2": "#8fb3d9", "BR-mix": "#7a7a7a", "Oracle": "#000000"}
MK = {"CAM": "o", "CAM-2": "o", "BR-mix": "s", "Oracle": "x"}
CASES = [("Normal", "shift +0.5sd", "Normal, shift +0.5 sd"), ("Normal", "shift +1sd", "Normal, shift +1 sd"),
         ("Exponential", "shift +0.5sd", "Exponential, shift +0.5 sd"), ("Normal", "scale x1.5", "Normal, scale ×1.5"),
         ("Normal", "scale x0.6", "Normal, scale ×0.6"), ("Normal", "outliers 20% x3", "Normal, 20% outliers")]
fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.2))
for ax, (di, ch, lab) in zip(axes.ravel(), CASES):
    g = d[(d.distribution == di) & (d.change == ch)]
    for mth in METH:
        s = g[g.method == mth].sort_values("gamma")
        y = s.trunc_delay.where(s.P_miss < 0.5)
        ax.plot(s.gamma, y, marker=MK[mth], ms=3.5, color=COL[mth], lw=2.0 if mth == "CAM" else 1.0, label=mth)
    kl = g.KL.iloc[0]
    gg = np.array(sorted(g.gamma.unique()))
    ax.plot(gg, np.log(gg) / kl, ls="--", color="#c26a1d", lw=1.0, label=r"$\log\gamma/I$")
    ax.set_xscale("log"); ax.set_title(lab, fontsize=8.5); ax.set_ylim(bottom=0)
    ax.set_xticks([1e2, 1e3, 1e4], ["$10^2$", "$10^3$", "$10^4$"]); ax.minorticks_off()
for ax in axes[1]: ax.set_xlabel(r"threshold $\gamma$")
for ax in axes[:, 0]: ax.set_ylabel("mean delay")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f"{FIG}/fig_gamma.pdf"); plt.close(fig)

lines = []
for di, ch, lab in CASES:
    g = d[(d.distribution == di) & (d.change == ch)]
    kl = g.KL.iloc[0]
    cells = [lab.replace("×", r"$\times$").replace("%", r"\%"), f"{kl:.3f}"]
    for mth in METH:
        s = g[g.method == mth].sort_values("gamma")
        if s.P_miss.max() > 0.5:
            cells += ["--", "--"]; continue
        L = np.log(s.gamma.values); y = s.trunc_delay.values
        b = np.polyfit(L, y, 1)[0]
        cells += [f"{b * kl:.1f}", f"{y[-1] / y[0]:.1f}"]
    lines.append(" & ".join(cells) + r" \\")
open(f"{TAB}/gamma.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
