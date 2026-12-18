"""Table C.1: slope of the mean delay of CAM in log(gamma), gamma in {1e3,1e4,1e5}, with oracle p-values, times
I(F1,F0) ('observed'), against the first-order limit I(F1,F0)/D_* ('limit'). Reads results_theory/oracle_delays.csv.
I and D_* by Monte Carlo (1e6 draws per scenario, seed 0), with the oracle p-values clipped to [1e-12, 1-1e-12]
as in the simulation. Scenarios with I = infinity are omitted."""
import os, sys, numpy as np, pandas as pd
from scipy import stats
from scipy.special import betaln
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import full as F
NU, LAM = 100, 0.05
F0 = {"Normal": stats.norm(), "Gamma(k=2)": stats.gamma(2.0), "Exponential": stats.expon(), "Gumbel(max)": stats.gumbel_r()}
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "results_theory/oracle_delays.csv")
d = d[d.tau >= NU].copy(); d["delay"] = d.tau - (NU - 1)
rng = np.random.default_rng(0); n = 1_000_000; rows = []
for dn, G in F0.items():
    s, mu, sd = F.spec(dn); x = s(rng, n)
    for k in F.CHANGES:
        x1 = F.apply_change(k, rng, x.copy(), mu, sd)
        if k.startswith("shift"): dd = float(k.split("+")[1].replace("sd", "")) * sd; f1 = lambda z: G.pdf(z - dd)
        elif k == "scale x1.5": f1 = lambda z: G.pdf(mu + (z - mu) / 1.5) / 1.5
        elif k == "scale x0.6": f1 = lambda z: G.pdf(mu + (z - mu) / 0.6) / 0.6
        else: f1 = lambda z: 0.8 * G.pdf(z) + 0.2 * G.pdf(mu + (z - mu) / 3) / 3
        with np.errstate(all="ignore"):
            kl = np.inf if np.any(G.pdf(x1) == 0) else np.mean(np.log(f1(x1)) - G.logpdf(x1))
        u = np.clip(G.sf(x1), 1e-12, 1 - 1e-12); mm, v = u.mean(), u.var(); c = mm * (1 - mm) / v - 1
        a, b = np.clip(mm * c, .05, 50), np.clip((1 - mm) * c, .05, 50)
        lb = (a - 1) * np.log(u) + (b - 1) * np.log1p(-u) - betaln(a, b)
        Ds = np.mean(np.log((1 - LAM) * np.minimum(np.exp(np.minimum(lb, 50)), 1e6) + LAM))
        g = d[(d.dist == dn) & (d.change == k)]
        if not np.isfinite(kl) or g.empty: continue
        t = g.groupby("gamma").delay.agg(lambda z: z[np.isfinite(z)].mean())
        t = t[t.index >= 1e3]; sl = np.polyfit(np.log(t.index.values), t.values, 1)[0]
        rows.append(dict(F0=dn, change=k, observed=sl * kl, limit=kl / Ds, ratio=sl * Ds,
                         missed_1e5=float(np.mean(~np.isfinite(g[g.gamma == 1e5].delay)))))
r = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(r.round(2).to_string(index=False))
print("\nobserved/limit: %d scenarios above the limit (by %.0f-%.0f%%), %d below"
      % ((r.ratio > 1).sum(), 100 * (r[r.ratio > 1].ratio.min() - 1), 100 * (r[r.ratio > 1].ratio.max() - 1), (r.ratio <= 1).sum()))
