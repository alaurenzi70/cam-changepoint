"""Table 4 (sensor-data benchmark, Section 5.5) and the numbers quoted there. Reads results_sensor/;
the drift split needs the data file (SDD_DATA)."""
import os, json, numpy as np, pandas as pd
os.makedirs("paper_outputs/tables", exist_ok=True)
LAB = {"CAM-4": "CAM", "B&R mixture": "BR-mix", "cpm-Lepage": "CPM-Lepage", "cpm-CvM": "CPM-CvM", "OKC": "OKC"}
geo = lambda x: float(np.exp(np.mean(np.log(x))))
S, R = {}, {}
for n in (400, 800):
    d = pd.read_csv(f"results_sensor/n{n}/delays.csv")
    T = d.pivot_table(index=["var", "a", "b"], columns="method", values="trunc_delay").rename(columns=LAB)[list(LAB.values())]
    M = d.pivot_table(index=["var", "a", "b"], columns="method", values="P_miss").rename(columns=LAB)[list(LAB.values())]
    r = T.div(T.min(axis=1), axis=0); R[n] = r
    S[n] = pd.DataFrame({"geo": r.apply(geo), "worst": r.max(), "first": (r == 1).sum(), "le1.5": (r <= 1.5).sum(),
                         "missed%": 100 * M.mean(), "miss>10%": (M > 0.1).sum()})
    print(f"\n=== n={n}, {len(T)} triples ===\n", S[n].round(2).to_string())
    print("\nworst triples for CAM\n", r.sort_values("CAM", ascending=False).head(6).round(2).to_string())
fw = lambda w: f"{w:.1f}" if w >= 10 else f"{w:.2f}"
lines = [m_ + " & " + " & ".join(sum([[f"{S[n].loc[m_, 'geo']:.2f}", fw(S[n].loc[m_, "worst"]), str(int(S[n].loc[m_, "first"])),
                                        f"{S[n].loc[m_, 'missed%']:.0f}"] for n in (400, 800)], [])) + r" \\" for m_ in LAB.values()]
open("paper_outputs/tables/sensor.tex", "w").write("\n".join(lines) + "\n"); print("\n" + "\n".join(lines))
# drift of the initial bets with the empirical post-change p-values (n=800 split quoted in the text)
f = os.environ.get("SDD_DATA", "Sensorless_drive_diagnosis.txt")
if os.path.exists(f):
    X = np.loadtxt(f); cls = X[:, -1].astype(int); eps = 0.5; rng = np.random.default_rng(0); rows = []
    for j, a, b, ks in json.load(open("results_sensor/combos.json"))["combos"]:
        xa = np.sort(X[cls == a, j]); xb = X[cls == b, j]
        hi = np.searchsorted(xa, xb, side="right"); lo = np.searchsorted(xa, xb, side="left")
        p = np.clip(1 - hi / len(xa) + rng.random(len(xb)) * (hi - lo) / len(xa), 1e-6, 1 - 1e-6)
        fd, fu = eps * p ** (eps - 1), eps * (1 - p) ** (eps - 1)
        drift = max(np.mean(np.log(v)) for v in (fd, fu, 0.5 * fd + 0.5 * fu, 6 * p * (1 - p)))
        rows.append(((j, a, b), drift))
    D = pd.Series(dict(rows)); r = R[800]["CAM"]; r.index = [tuple(i) for i in r.index]
    pos = D.reindex(r.index) > 0.05
    print("\nn=800, max drift of the initial bets > 0.05: %d triples, geo ratio of CAM %.2f; otherwise %d triples, %.2f"
          % (pos.sum(), geo(r[pos]), (~pos).sum(), geo(r[~pos])))
