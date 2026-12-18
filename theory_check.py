"""Numerical check of the delay theorem (Appendix C, Table C.1): CAM as in the main study (full.METHODS['CAM-4']),
oracle p-values u = 1 - F0(x), change at nu=100, thresholds gamma in {1e2,1e3,1e4,1e5}, 1000 runs per scenario.
   python theory_check.py 1000 results_theory/oracle_delays.csv     (then: python theory_table.py)"""
import os, sys, zlib, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam_grid6 as m, full as F
GAMMAS = [1e2, 1e3, 1e4, 1e5]; NU, POST = 100, 2000
F0 = {"Normal": stats.norm(), "Gamma(k=2)": stats.gamma(2.0), "Exponential": stats.expon(), "Gumbel(max)": stats.gumbel_r()}
def job(args):
    d, k, reps = args; sample, mu, sd = F.spec(d)
    seeds = m.make_seed_sequence(500_000 + zlib.crc32(f"{d}|{k}".encode()) % 100_000, reps); rows = []
    for r, s in enumerate(seeds):
        rng = np.random.default_rng(s); x0 = sample(rng, NU - 1); x1 = F.apply_change(k, rng, sample(rng, POST), mu, sd)
        u = np.clip(F0[d].sf(np.concatenate([x0, x1])), 1e-12, 1 - 1e-12)
        tr = np.asarray(m.compute_detector_trajectory(F.METHODS["CAM-4"][1](None, s), u))
        for g in GAMMAS:
            hit = np.nonzero(tr >= g)[0]; rows.append((d, k, g, r, float(hit[0] + 1) if len(hit) else np.inf))
    return rows
if __name__ == "__main__":
    reps = int(sys.argv[1]); out = sys.argv[2]; os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with Pool(F.NPROC) as p: rows = sum(p.map(job, [(d, k, reps) for d in F.DISTS for k in F.CHANGES]), [])
    pd.DataFrame(rows, columns=["dist", "change", "gamma", "rep", "tau"]).to_csv(out, index=False)
