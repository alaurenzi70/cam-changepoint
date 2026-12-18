"""Validate the OKC port against Wei & Xie (2026, JRSS-B), d = 20, w = B_max = 50, N = 15, M = 10,000:
(1) Monte Carlo thresholds b for ARL 500-5000 (their Fig. 3, N(0,I) and Laplace(0,I) pre-change);
(2) EDD at the ARL-1000 threshold with the change at time 1 (their Figs 4 and 7):
    N(0,0.2 I); 0.3 N(0,I) + 0.7 N(0,4 I); Laplace(0,2); Uniform[-2,2]."""
import json, sys, time
from multiprocessing import Pool
import numpy as np
from okc_md import OKCMD

D, M, L, R0, R1 = 20, 10_000, 8_000, 400, 400
PRE = {"Normal": lambda r, s: r.normal(size=s), "Laplace": lambda r, s: r.laplace(size=s)}
POST = {"N(0,0.2I)": lambda r, n: r.normal(scale=np.sqrt(0.2), size=(n, D)),
        "mix 0.3N(0,I)+0.7N(0,4I)": lambda r, n: r.normal(size=(n, D)) * np.where(r.random((n, 1)) < 0.3, 1.0, 2.0),
        "Laplace(0,2)": lambda r, n: r.laplace(scale=2.0, size=(n, D)),
        "U[-2,2]": lambda r, n: r.uniform(-2, 2, size=(n, D))}
ARLS = [500, 1000, 2000, 3000, 5000]


def null_traj(job):
    dist, seed = job
    r = np.random.default_rng(seed)
    det = OKCMD(PRE[dist](r, (M, D)))
    x = PRE[dist](r, (L, D))
    return np.array([det.step(v) for v in x])


def arl_hat(trajs, b):
    taus = np.array([(np.argmax(t >= b) + 1) if (t >= b).any() else np.inf for t in trajs])
    al = np.isfinite(taus)
    return np.minimum(taus, L).sum() / max(al.sum(), 1)


def thr_for(trajs, arl):
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if arl_hat(trajs, mid) < arl else (lo, mid)
    return hi


def edd(job):
    name, b, seed = job
    r = np.random.default_rng(seed)
    det = OKCMD(r.normal(size=(M, D)))
    for t, v in enumerate(POST[name](r, 200), 1):
        if det.step(v) >= b:
            return t
    return np.inf


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    with Pool(2) as pool:
        for dist in PRE:
            tr = pool.map(null_traj, [(dist, 7_000 + 13 * i + (dist == "Laplace") * 100_000) for i in range(R0)])
            out[dist] = {a: thr_for(tr, a) for a in ARLS}
            print(dist, {a: round(v, 2) for a, v in out[dist].items()}, f"[{time.time()-t0:.0f}s]", flush=True)
        b = out["Normal"][1000]
        for name in POST:
            taus = np.array(pool.map(edd, [(name, b, 50_000 + i) for i in range(R1)]))
            out[name] = dict(EDD=float(np.mean(taus[np.isfinite(taus)])), miss=float(np.mean(~np.isfinite(taus))))
            print(name, out[name], f"[{time.time()-t0:.0f}s]", flush=True)
    json.dump(out, open("okc_validation.json", "w"), indent=1, default=float)
