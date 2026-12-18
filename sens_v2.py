"""Sensitivity of CAM to its tuning constants (internal check). One parameter at a time; each configuration
recalibrated to the common target of the main study (n = 800) on 1,000 normal in-control runs; delays on the
same paths and seeds as the main study (1,000 runs per scenario)."""
import json, os, time, zlib
os.environ.setdefault("CAM_NBURN", "800")
from multiprocessing import Pool
import numpy as np, pandas as pd
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam_grid6 as m
import full as F
from pilot2 import CAMMulti, CAMU, CAMCenter

G = 200.0
BASE = dict(eps=0.5, gamma0=10.0, min_win=8, lam=0.05, delta0=0.01)
CONFIGS = [dict(BASE)] + [dict(BASE, **{k: v}) for k, vs in
           [("eps", [0.3, 0.7]), ("gamma0", [5.0, 20.0]), ("min_win", [4, 16]), ("lam", [0.01, 0.2]), ("delta0", [0.0, 0.05])] for v in vs]
CASES = [("Normal", "shift +0.5sd"), ("Exponential", "shift +0.5sd"), ("Normal", "scale x1.5"),
         ("Normal", "scale x0.6"), ("Normal", "outliers 20% x3")]


def make(c):
    m.CAM_DELTA0 = c["delta0"]
    kw = dict(eps=c["eps"], gamma0=c["gamma0"], min_win=c["min_win"], lam=c["lam"])
    return CAMMulti(G, [lambda g, C=C: C(g, **kw) for C in (m.CAMCUSUM, m.CAMLargePCUSUM, CAMU, CAMCenter)])


def _cal(job):
    i, s = job
    return i, m.compute_detector_trajectory(make(CONFIGS[i]), F.simulate("Normal", None, F.H_CAL, s)[0])


def _cell(job):
    i, d, k, thr = job
    seeds = m.make_seed_sequence(60_000 + zlib.crc32(f"{d}|{k}".encode()) % 100_000, F.R_DEL)
    taus = np.array([m.alarm_time_from_signal(make(CONFIGS[i]), F.simulate(d, k, F.H_DEL, s, nu=F.NU)[0], thr) for s in seeds])
    return i, d, k, m._cond_delay(taus, F.NU, F.H_DEL)


if __name__ == "__main__":
    t0 = time.time()
    target = json.load(open("results_full/calibration.json"))["target"]
    with Pool(2) as pool:
        res = pool.map(_cal, [(i, s) for i in range(len(CONFIGS)) for s in m.make_seed_sequence(910_000, 1000)], chunksize=20)
        thr = {i: F.calibrate_thr(np.vstack([t for j, t in res if j == i]), target, F.H_CAL) for i in range(len(CONFIGS))}
        print("thresholds", {i: round(v, 1) for i, v in thr.items()}, f"[{time.time()-t0:.0f}s]", flush=True)
        rows = []
        for i, d, k, s in pool.imap_unordered(_cell, [(i, d, k, thr[i]) for i in range(len(CONFIGS)) for d, k in CASES]):
            rows.append(dict(cfg=i, **CONFIGS[i], thr=thr[i], distribution=d, change=k, **s))
    pd.DataFrame(rows).to_csv("sensitivity_v2.csv", index=False)
    print(f"done [{time.time()-t0:.0f}s]")
