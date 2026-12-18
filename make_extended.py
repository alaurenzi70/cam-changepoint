"""Table 3 (60 scenarios: the 24 of Section 5.3 and the 36 of Section 5.4) and the numbers quoted in Section 5.4.
Reads results_full*/delays_all.csv, results_cvm/delays_all.csv and results_extended/ext_n*.csv."""
import os, numpy as np, pandas as pd
os.makedirs("paper_outputs/tables", exist_ok=True)
KEEP = ["CAM-4", "B&R mixture", "cpm-Lepage", "cpm-CvM", "OKC"]
LAB = {"CAM-4": "CAM", "B&R mixture": "BR-mix", "cpm-Lepage": "CPM-Lepage", "cpm-CvM": "CPM-CvM", "OKC": "OKC"}
FAM = {"shift +0.25sd": "small level shift", "shift +0.5sd": "level shift", "shift +1sd": "level shift", "shift +2sd": "level shift",
       "scale x1.25": "small scale change", "scale x0.8": "small scale change", "scale x1.5": "scale change", "scale x0.6": "scale change",
       "outliers 10% x3": "contamination", "outliers 20% x3": "contamination", "loc+scale": "level+scale up", "loc+mild scale": "level+scale up",
       "loc+scale down": "level up, scale down", "shape Laplace": "shape", "shape Uniform": "shape"}
geo = lambda x: float(np.exp(np.mean(np.log(x))))
def ratios(n):
    main = pd.read_csv("results_full/delays_all.csv" if n == 800 else "results_full_n400/delays_all.csv")
    cvm = pd.read_csv("results_cvm/delays_all.csv"); cvm = cvm[cvm.n_burn == n].drop(columns="n_burn")
    d = pd.concat([main, cvm, pd.read_csv(f"results_extended/ext_n{n}.csv")]); d = d[d.method.isin(KEEP)]
    T = d.pivot_table(index=["distribution", "change"], columns="method", values="trunc_delay")[KEEP].dropna()
    Mi = d.pivot_table(index=["distribution", "change"], columns="method", values="P_miss")[KEEP]
    return T.div(T.min(axis=1), axis=0).rename(columns=LAB), Mi.rename(columns=LAB), set(main.change)
rows = {}
for n in (400, 800):
    r, Mi, main_kinds = ratios(n); cols = list(LAB.values())
    assert len(r) == 60, len(r)
    S = pd.DataFrame({"geo": r.apply(geo), "worst": r.max(), "first": (r == 1).sum(), "le1.5": (r <= 1.5).sum(),
                      "miss>10%": (Mi > 0.10).sum()})
    print(f"\n=== n={n}: ratio to the fastest of the five methods, 60 scenarios ===\n", S.round(2).to_string())
    fam = r.groupby([FAM[c] for c in r.index.get_level_values(1)]).agg(geo).round(2)
    print("\ngeometric mean by family\n", fam.to_string())
    new = ~r.index.get_level_values(1).isin(main_kinds)
    print("\nCAM on the 36 new scenarios only: geo %.2f, worst %.2f" % (geo(r[new]["CAM"]), r[new]["CAM"].max()))
    print("\nscenarios with CAM > 1.5 x fastest\n", r[r.CAM > 1.5].sort_values("CAM", ascending=False).round(2).to_string())
    print("\nmax P_miss of CAM by change\n", Mi[new].groupby(level=1)["CAM"].max().round(2).to_string())
    rows[n] = S
fmt = lambda w: f"{w:.1f}" if w >= 10 else f"{w:.2f}"
lines = []
for m_ in LAB.values():
    c = []
    for n in (400, 800):
        s = rows[n].loc[m_]; c += [f"{s['geo']:.2f}", fmt(s["worst"]), str(int(s["first"])), str(int(s["le1.5"]))]
    lines.append(m_ + " & " + " & ".join(c) + r" \\")
open("paper_outputs/tables/extended.tex", "w").write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
