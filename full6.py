"""Detection delay as a function of the alarm threshold gamma (design form: alarm at gamma,
switching level gamma0 = 10), n = 800, nu = 100, 1,000 runs per cell, 1,500 observations after the change.
Every detector here is an e-detector at threshold gamma, so its in-control ARL is at least gamma.
Methods: CAM (four components), CAM-2, BR-mix, and the oracle CUSUM (known F0, F1, alarm when
exp(CUSUM) >= gamma). First-order reference: log(gamma) / KL(F1, F0).
   python full6.py run ; python full6.py collect"""
import math, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import norm
import cam_grid6 as m
import full as F
from pilot2 import CAMMulti, CAMU, CAMCenter

OUT = "results_gamma"
os.makedirs(f"{OUT}/cells", exist_ok=True)
GAMMAS = [10 ** 2, 10 ** 2.5, 10 ** 3, 10 ** 3.5, 10 ** 4]
NU, POST, REPS = 100, 1500, 1000
H = NU - 1 + POST


def _llr_normal_scale(c):
    return lambda x: -math.log(c) - 0.5 * x * x * (1 / c ** 2 - 1)


def _llr_normal_contam(x):
    f0 = norm.pdf(x)
    return math.log(0.8 + 0.2 * norm.pdf(x / 3.0) / 3.0 / f0) if abs(x) < 30 else 50.0


CASES = {  # (dist, change): (oracle llr, KL)
    ("Normal", "shift +0.5sd"): (lambda x: 0.5 * x - 0.125, 0.125),
    ("Normal", "shift +1sd"): (lambda x: x - 0.5, 0.5),
    ("Normal", "scale x1.5"): (_llr_normal_scale(1.5), 0.5 * (1.5 ** 2 - 1 - math.log(1.5 ** 2))),
    ("Normal", "scale x0.6"): (_llr_normal_scale(0.6), 0.5 * (0.6 ** 2 - 1 - math.log(0.6 ** 2))),
    ("Normal", "outliers 20% x3"): (_llr_normal_contam, None),
    ("Exponential", "shift +0.5sd"): (lambda x: 0.5 if x > 0.5 else -50.0, 0.5),
}


def kl_contam():
    x = np.linspace(-40, 40, 400_001)
    f1 = 0.8 * norm.pdf(x) + 0.2 * norm.pdf(x / 3) / 3
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(f1 > 0, f1 * (np.log(f1) - norm.logpdf(x)), 0.0)
    return float(np.trapezoid(v, x))


def first_crossing(traj, levels):
    out = []
    for g in levels:
        idx = np.flatnonzero(traj >= g)
        out.append(float(idx[0] + 1) if len(idx) else np.inf)
    return out


def _job(job):
    dist, kind = job
    llr = CASES[(dist, kind)][0]
    seeds = m.make_seed_sequence(120_000 + zlib.crc32(f"{dist}|{kind}".encode()) % 100_000, REPS)
    taus = {}
    for s in seeds:
        ps, xb, xm = F.simulate(dist, kind, H, s, nu=NU)
        for g in GAMMAS:
            for nm, det in (("CAM", CAMMulti(g, [m.CAMCUSUM, m.CAMLargePCUSUM, CAMU, CAMCenter])),
                            ("CAM-2", m.CAMTwoSidedDetector(g))):
                taus.setdefault((nm, g), []).append(m.alarm_time_from_signal(det, ps, g))
        # threshold-free detectors: one trajectory, all thresholds (stop once the largest is crossed)
        for nm, det, sig in (("BR-mix", F.BRTwoSided(), ps), ("Oracle", m.OracleCUSUM(llr), xm)):
            tr = np.empty(len(sig)); last = len(sig)
            for i, v in enumerate(sig):
                tr[i] = det.step(v)
                if tr[i] >= GAMMAS[-1]:
                    last = i + 1; break
            for g, t in zip(GAMMAS, first_crossing(tr[:last], GAMMAS)):
                taus.setdefault((nm, g), []).append(t)
    rows = []
    for (nm, g), t in taus.items():
        rows.append(dict(distribution=dist, change=kind, method=nm, gamma=g, **m._cond_delay(np.array(t), NU, H)))
    return dist, kind, rows


if __name__ == "__main__":
    if sys.argv[1] == "run":
        t0 = time.time()
        jobs = [c for c in CASES if not os.path.exists(f"{OUT}/cells/{c[0]}|{c[1]}.csv".replace(" ", "_"))]
        with Pool(F.NPROC) as pool:
            for dist, kind, rows in pool.imap_unordered(_job, jobs):
                pd.DataFrame(rows).to_csv(f"{OUT}/cells/{dist}|{kind}.csv".replace(" ", "_"), index=False)
                print(f"{dist} {kind} done [{time.time()-t0:.0f}s]", flush=True)
    else:
        kl = {k: (v[1] if v[1] is not None else kl_contam()) for k, v in CASES.items()}
        df = pd.concat([pd.read_csv(f"{OUT}/cells/{f}") for f in os.listdir(f"{OUT}/cells")])
        df["KL"] = [kl[(d, c)] for d, c in zip(df.distribution, df.change)]
        df.to_csv(f"{OUT}/gamma_all.csv", index=False)
        print(df.pivot_table(index=["distribution", "change", "gamma"], columns="method", values="trunc_delay").round(1))
