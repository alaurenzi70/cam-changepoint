import json, os, numpy as np, pandas as pd, matplotlib
os.makedirs("paper_outputs/img", exist_ok=True); os.makedirs("paper_outputs/tables", exist_ok=True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "serif"})
NAME = {"CAM-4": "CAM", "CAM": "CAM-2", "B&R mixture": "BR-mix", "cpm-Lepage": "CPM-Lepage", "cpm-CvM": "CPM-CvM", "OKC": "OKC"}
COL = {"CAM": "#1f5fa8", "CAM-2": "#8fb3d9", "BR-mix": "#7a7a7a", "CPM-Lepage": "#c26a1d", "CPM-CvM": "#e0a85a", "OKC": "#4f8f4f"}
M = ["CAM", "CAM-2", "BR-mix", "CPM-Lepage", "CPM-CvM", "OKC"]
c = pd.read_csv("results_curves/curves.csv"); c["method"] = c.method.map(NAME)
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for mm in M:
    s = c[c.method == mm]
    ax.plot(s.m, s.P, color=COL[mm], lw=2.0 if mm == "CAM" else 1.0, label=mm)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("monitoring time $m$"); ax.set_ylabel(r"$P_0(\tau\leq m)$")
ax.set_ylim(1e-3, 1); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("paper_outputs/img/fig_curves.pdf"); plt.close(fig)

d5 = pd.read_csv("results_curves/delays500.csv"); d5["method"] = d5.method.map(NAME)
main = pd.read_csv("results_full/delays_all.csv"); main["method"] = main.method.map({"CAM-4": "CAM", "CAM": "CAM-2", "B&R mixture": "BR-mix", "cpm-Lepage": "CPM-Lepage", "OKC": "OKC"})
cvm = pd.read_csv("results_cvm/delays_all.csv"); cvm = cvm[cvm.n_burn == 800]; cvm["method"] = "CPM-CvM"
main = pd.concat([main, cvm])
main = main[main.distribution.isin(["Normal", "Exponential"]) & main.method.isin(M)]
out = {}
for lab, d in (("500", d5), ("1626", main)):
    t = d.pivot_table(index=["distribution", "change"], columns="method", values="trunc_delay")[M]
    r = t.div(t.min(axis=1), axis=0)
    out[lab] = dict(worst=r.max().round(2).to_dict(), geo=np.exp(np.log(r).mean()).round(2).to_dict(), wins=(r == 1).sum().to_dict(), t=t)
    print(lab, out[lab]["worst"], out[lab]["geo"], out[lab]["wins"])
th = json.load(open("results_curves/thr500.json")); print(th)
t5 = out["500"]["t"]
DL = {"Normal": "Normal", "Exponential": "Exponential"}
CL = {"shift +0.5sd": "shift +0.5 sd", "shift +1sd": "shift +1 sd", "shift +2sd": "shift +2 sd", "scale x1.5": r"scale $\times$1.5", "scale x0.6": r"scale $\times$0.6", "outliers 20% x3": r"20\% outliers"}
mi = d5.pivot_table(index=["distribution", "change"], columns="method", values="P_miss")[M]
lines = []
for dist in ("Normal", "Exponential"):
    for ch in CL:
        row = t5.loc[(dist, ch)]; best = row.min(); cells = []
        for mm in M:
            v = row[mm]; s = f"{v:.1f}" if v < 100 else f"{v:.0f}"
            s = r"\textbf{" + s + "}" if v == best else s
            if mi.loc[(dist, ch), mm] > 0.05: s += r"$^\dagger$"
            cells.append(s)
        lines.append(f"{DL[dist]} & {CL[ch]} & " + " & ".join(cells) + r" \\")
    lines.append(r"\addlinespace")
lines.append(r"\midrule")
lines.append(r"\multicolumn{2}{l}{Worst ratio, ARL$_0=500$} & " + " & ".join(f"{out['500']['worst'][mm]:.2f}" for mm in M) + r" \\")
lines.append(r"\multicolumn{2}{l}{Worst ratio, main target} & " + " & ".join(f"{out['1626']['worst'][mm]:.2f}" for mm in M) + r" \\")
lines.append(r"\multicolumn{2}{l}{Geometric mean, ARL$_0=500$} & " + " & ".join(f"{out['500']['geo'][mm]:.2f}" for mm in M) + r" \\")
lines.append(r"\multicolumn{2}{l}{Geometric mean, main target} & " + " & ".join(f"{out['1626']['geo'][mm]:.2f}" for mm in M) + r" \\")
open("paper_outputs/tables/arl500.tex", "w").write("\n".join(lines) + "\n")
