"""
Main simulation study (Section 5.3): calibration, 24 scenarios x n = 800 / 400, collection.

  python full.py calibrate   -> results_full/calibration.json, calibration_check.csv
  python full.py evaluate    -> results_full/cells/<cell>.csv  (resumable: existing cells are skipped)
  python full.py collect     -> results_full/delays_all.csv

Design
  burn-in n = 800 (all methods), monitoring change at nu = 100, horizon 800 after start.
  Common target = realised in-control ARL (horizon 2500) of two-sided CAM at design gamma = 200 in the
  original version of the study; it is fixed below at that value (TARGET), and every method, CAM-2 included,
  is calibrated to it by bisection.
  Conformal methods and cpm-Lepage are distribution-free: one calibration on Normal paths,
  checked on Exponential paths. OKC is calibrated separately for each in-control law.
  All detectors are two-sided (direction of change unknown).
"""
import json
import math
import os
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

import cam_grid6 as m
from cam_mixture import MixturePowerBilateral
from pilot2 import CAMMulti, CAMU, CAMCenter, OKCStable

OUT = os.environ.get("CAM_OUT", "results_full")
os.makedirs(f"{OUT}/cells", exist_ok=True)

GAMMA = 200.0
N_BURN = int(os.environ.get("CAM_NBURN", 800))
TARGET = {800: 1626.1235, 400: 1622.6215}[N_BURN]   # common target ARL of the paper (Appendix: protocol)
H_CAL, R_CAL = 2500, 2000
H_DEL, R_DEL, NU = 800, 1000, 100
R_CHECK = 500
OKC_B, OKC_N = int(os.environ.get("CAM_OKC_B", 50)), int(os.environ.get("CAM_OKC_N", 15))           # defaults of Wei & Xie's code (needs 16*50 <= n)
NPROC = os.cpu_count() or 2


# ---------------------------------------------------------------------------
# Detectors not in the pilot
# ---------------------------------------------------------------------------
BR_THETA = np.array([0.15, 0.30, 0.50, 0.75, 1.0])


class BRPruned:
    """Bhattacharyya & Ramdas restarted mixture (ARL version, unit weights), one side.
    Exact pruning: a restart whose log-products are <= 0 for every theta is dominated forever
    by the restart that starts at the next time (same future increments, start value 0)."""

    def __init__(self, side="small"):
        self.side = side
        self.th = BR_THETA
        self.logth = np.log(self.th)
        self.L = np.empty((0, len(self.th)))

    def step(self, p):
        q = p if self.side == "small" else 1.0 - p
        lf = self.logth + (self.th - 1.0) * math.log(min(max(q, 1e-300), 1.0))
        L = np.vstack([self.L + lf, lf[None, :]])
        mx = L.max(axis=1)
        logmix = mx + np.log(np.exp(L - mx[:, None]).mean(axis=1))
        z = float(np.exp(min(logmix.max(), 700.0)))
        self.L = L[mx > 0.0]
        return z


class BRTwoSided:
    def __init__(self):
        self.s, self.l = BRPruned("small"), BRPruned("large")

    def step(self, p):
        return 0.5 * (self.s.step(p) + self.l.step(p))


class FixedUBet:
    def __init__(self, eps=0.5):
        self.e, self.M = eps, 0.0

    def step(self, p):
        e = self.e
        self.M = (0.5 * e * p ** (e - 1) + 0.5 * e * (1 - p) ** (e - 1)) * max(self.M, 1.0)
        return self.M


class CPMLepage:
    """Change-point model with the Lepage statistic (Hawkins & Deng 2010; Ross, Tasoulis & Adams 2011;
    R package cpm). At time t the sequence (burn-in + monitoring) is split at every candidate k after
    the burn-in; statistic = max_k [ standardised Mann-Whitney^2 + standardised Mood^2 ].
    Difference from the package: a constant threshold calibrated by simulation to the common ARL,
    instead of the package's tabulated time-varying thresholds; splits restricted to k >= n
    (the burn-in is known to be in control), with at least 2 observations after the split."""

    def __init__(self, x_ref, min_post=2):
        self.vals = list(np.asarray(x_ref, float))
        self.n0 = len(self.vals)
        self.min_post = min_post
        x = np.asarray(self.vals)
        self.r = np.argsort(np.argsort(x)).astype(float) + 1.0    # ranks 1..N
        self.sorted = np.sort(x)

    def step(self, xnew):
        pos = int(np.searchsorted(self.sorted, xnew))          # number of values < xnew
        self.r[self.r > pos] += 1.0
        self.r = np.append(self.r, pos + 1.0)
        self.sorted = np.insert(self.sorted, pos, xnew)
        N = len(self.r)
        mpost = np.arange(N - self.n0, self.min_post - 1, -1)  # post-split sizes for k = n0..N-min_post
        if len(mpost) == 0:
            return 0.0
        a = self.r[self.n0:]                                     # ranks of monitoring obs, in time order
        c = (N + 1) / 2.0
        S1 = np.cumsum(a[::-1])[::-1]                             # sum of ranks from position j to end
        S2 = np.cumsum(((a - c) ** 2)[::-1])[::-1]
        S1, S2 = S1[: len(mpost)], S2[: len(mpost)]
        k = N - mpost
        mw = (S1 - mpost * c) / np.sqrt(k * mpost * (N + 1) / 12.0)
        mood = (S2 - mpost * (N * N - 1) / 12.0) / np.sqrt(k * mpost * (N + 1) * (N * N - 4) / 180.0)
        return float(np.max(mw * mw + mood * mood))


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
DISTS = ["Normal", "Gamma(k=2)", "Exponential", "Gumbel(max)"]
CHANGES = ["shift +0.5sd", "shift +1sd", "shift +2sd", "scale x1.5", "scale x0.6", "outliers 20% x3"]


def spec(dist):
    s = m._dist_spec(dist)
    return s["sample"], s["mean"], s["sd"]


def apply_change(kind, r, x, mu, sd):
    if kind.startswith("shift"):
        d = float(kind.split("+")[1].replace("sd", ""))
        return x + d * sd
    if kind == "scale x1.5":
        return mu + 1.5 * (x - mu)
    if kind == "scale x0.6":
        return mu + 0.6 * (x - mu)
    if kind == "outliers 20% x3":
        return np.where(r.random(len(x)) < 0.2, mu + 3.0 * (x - mu), x)
    raise ValueError(kind)


def simulate(dist, kind, horizon, seed, nu=None):
    sample, mu, sd = spec(dist)
    rng = np.random.default_rng(seed)
    xb = sample(rng, N_BURN)
    n_pre = horizon if nu is None else min(nu - 1, horizon)
    x0 = sample(rng, n_pre)
    x1 = sample(rng, horizon - n_pre)
    if kind is not None and len(x1):
        x1 = apply_change(kind, rng, x1, mu, sd)
    xm = np.concatenate([x0, x1])
    return m.online_conformal_pvalues(xb, xm, rng), xb, xm


# method name -> (input, factory(xb, seed))   input: "p" conformal p-values, "x" raw data
METHODS = {
    "CAM": ("p", lambda xb, s: m.CAMTwoSidedDetector(GAMMA)),
    "CAM-4": ("p", lambda xb, s: CAMMulti(GAMMA, [m.CAMCUSUM, m.CAMLargePCUSUM, CAMU, CAMCenter])),
    "B&R mixture": ("p", lambda xb, s: BRTwoSided()),
    "MixturePower": ("p", lambda xb, s: MixturePowerBilateral()),
    "Power(fixed)": ("p", lambda xb, s: m.PowerCUSUMBilateral(0.5)),
    "U-bet(fixed)": ("p", lambda xb, s: FixedUBet(0.5)),
    "cpm-Lepage": ("x", lambda xb, s: CPMLepage(xb)),
    "OKC": ("x", lambda xb, s: OKCStable(xb, B_max=OKC_B, n_blk=OKC_N, seed=s)),
}
DIST_FREE = [k for k in METHODS if k != "OKC"]


def run_traj(name, path, seed):
    kind, fac = METHODS[name]
    ps, xb, xm = path
    return m.compute_detector_trajectory(fac(xb, seed), ps if kind == "p" else xm)


def run_alarm(name, path, seed, thr):
    kind, fac = METHODS[name]
    ps, xb, xm = path
    return m.alarm_time_from_signal(fac(xb, seed), ps if kind == "p" else xm, thr)


def calibrate_thr(trajs, target, horizon):
    lo, hi = float(np.min(trajs)) - 1e-9, float(np.max(trajs)) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if m._arl_cens_from_trajs(trajs, mid, horizon)[0] < target:
            lo = mid
        else:
            hi = mid
    return hi


# ---------------------------------------------------------------------------
# OKC analytic threshold (Wei & Xie, ARL_approx_skew_correct.m), moments by MC from the true F0
# ---------------------------------------------------------------------------
def _Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _nu(x):
    return (2 / x * (_Phi(x / 2) - 0.5)) / (x / 2 * _Phi(x / 2) + math.exp(-x * x / 8) / math.sqrt(2 * math.pi))


def okc_analytic_threshold(dist, target, n_mc=200_000, seed=11):
    sample, _, _ = spec(dist)
    r = np.random.default_rng(seed)
    x0, x1, x2, x3, x4, x5, y0, y1, y2 = (sample(r, n_mc) for _ in range(9))
    ref = sample(r, 2000)
    d = np.abs(ref[:, None] - ref[None, :])
    bw = float(np.median(d[d > 0]))
    k = lambda a, b: np.exp(-(a - b) ** 2 / (2 * bw * bw))
    h = lambda a, ap, y, yp: k(a, ap) + k(y, yp) - k(a, yp) - k(ap, y)
    t0101 = h(x0, x1, y0, y1); t1212 = h(x1, x2, y1, y2); t2020 = h(x2, x0, y2, y0)
    t3420 = h(x3, x4, y2, y0); t2312 = h(x2, x3, y1, y2); t4520 = h(x4, x5, y2, y0)
    t2301 = h(x2, x3, y0, y1); t4501 = h(x4, x5, y0, y1)
    Eh_sq = np.mean(t0101 ** 2); Covh = np.mean(t2301 * t0101) - t0101.mean() * t2301.mean()
    E1 = np.mean(t0101 * t1212 * t2020); E2 = np.mean(t0101 * t1212 * t3420)
    E3 = np.mean(t0101 * t2312 * t4520); E4 = np.mean(t0101 * t2301 * t4501)
    Ecube = np.mean(t0101 ** 3); Esqh2 = np.mean(t0101 ** 2 * t2301)
    N = OKC_N
    omega = np.arange(2, OKC_B + 1, 2)
    var = (Eh_sq / N + (1 - 1 / N) * Covh) / (omega * (omega - 1) / 2)
    T1 = (E1 + 3 * (N - 1) * E2 + (N - 1) * (N - 2) * E3) / N ** 2
    T2 = (Ecube + 3 * (N - 1) * Esqh2 + (N - 1) * (N - 2) * E4) / N ** 2
    c3 = (8 * (omega - 2) / (omega ** 2 * (omega - 1) ** 2) * T1 + 4 / (omega ** 2 * (omega - 1) ** 2) * T2) / var ** 1.5

    def arl(b):
        s = 0.0
        for B, c in zip(omega, c3):
            th = (-1 + math.sqrt(1 + 2 * b * c)) / c if c > 0 else b
            t2 = (2 * B - 1) / B / (B - 1)
            s += math.exp(th * th / 2 + c * th ** 3 / 6 - th * b) * t2 * _nu(th * math.sqrt(2 * t2))
        return math.sqrt(2 * math.pi) / b / s

    lo, hi = 0.5, 50.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if arl(mid) < target else (lo, mid)
    return hi


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def _cal_job(job):
    name, dist, seed = job
    path = simulate(dist, None, H_CAL, seed)
    return name, dist, run_traj(name, path, seed)


def stage_calibrate():
    t0 = time.time()
    seeds_n = m.make_seed_sequence(910_000, R_CAL)
    jobs = [(nm, "Normal", s) for nm in METHODS for s in seeds_n]
    for d in DISTS[1:]:
        jobs += [("OKC", d, s) for s in m.make_seed_sequence(920_000 + zlib.crc32(d.encode()) % 1000, R_CAL)]
    seeds_e = m.make_seed_sequence(930_000, R_CHECK)
    jobs += [(nm, "Exponential", s) for nm in DIST_FREE for s in seeds_e]
    trajs = {}
    with Pool(NPROC) as pool:
        for i, (nm, d, tr) in enumerate(pool.imap_unordered(_cal_job, jobs, chunksize=8)):
            trajs.setdefault((nm, d), []).append(tr)
            if i % 2000 == 0:
                print(f"  cal {i}/{len(jobs)}  [{time.time()-t0:.0f}s]", flush=True)
    trajs = {k: np.vstack(v) for k, v in trajs.items()}
    target = TARGET
    _, cens = m._arl_cens_from_trajs(trajs[("CAM", "Normal")], GAMMA, H_CAL)   # censoring of CAM-2 at gamma=200 (information only)
    thr = {nm: calibrate_thr(trajs[(nm, "Normal")], target, H_CAL) for nm in DIST_FREE}
    thr_okc = {d: calibrate_thr(trajs[("OKC", d)], target, H_CAL) for d in DISTS}
    rows = []
    for nm in DIST_FREE:
        rows.append(dict(method=nm, threshold=thr[nm],
                         ARL_normal=m._arl_cens_from_trajs(trajs[(nm, "Normal")], thr[nm], H_CAL)[0],
                         ARL_exponential_check=m._arl_cens_from_trajs(trajs[(nm, "Exponential")], thr[nm], H_CAL)[0]))
    okc_an = {}
    for d in DISTS:
        b = okc_analytic_threshold(d, target)
        okc_an[d] = b
        rows.append(dict(method=f"OKC [{d}]", threshold=thr_okc[d],
                         ARL_normal=m._arl_cens_from_trajs(trajs[("OKC", d)], thr_okc[d], H_CAL)[0],
                         OKC_analytic_threshold=b,
                         ARL_with_analytic_threshold=m._arl_cens_from_trajs(trajs[("OKC", d)], b, H_CAL)[0]))
    pd.DataFrame(rows).to_csv(f"{OUT}/calibration_check.csv", index=False)
    json.dump(dict(target=target, censored=cens, thr=thr, thr_okc=thr_okc, okc_analytic=okc_an,
                   n_burn=N_BURN, H_CAL=H_CAL, R_CAL=R_CAL, v2=True), open(f"{OUT}/calibration.json", "w"), indent=1)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"target ARL {target:.1f} (censored {cens:.3f}); calibration done in {time.time()-t0:.0f}s", flush=True)


def _cell_job(job):
    dist, kind, name, thr = job
    seeds = m.make_seed_sequence(60_000 + zlib.crc32(f"{dist}|{kind}".encode()) % 100_000, R_DEL)
    taus = np.array([run_alarm(name, simulate(dist, kind, H_DEL, s, nu=NU), s, thr) for s in seeds])
    return dist, kind, name, taus


def _oracle_job(job):
    dist, kind, target = job
    D = float(kind.split("+")[1].replace("sd", ""))
    sc, _, _ = m._scenario_for(dist, D, nu=NU)
    seeds0 = m.make_seed_sequence(940_000 + zlib.crc32(dist.encode()) % 1000, 1000)
    raw0 = [simulate(dist, None, H_CAL, s)[2] for s in seeds0]
    tr = np.vstack([m.compute_detector_trajectory(m.OracleCUSUM(sc.llr), x) for x in raw0])
    h = calibrate_thr(tr, target, H_CAL)
    seeds = m.make_seed_sequence(60_000 + zlib.crc32(f"{dist}|{kind}".encode()) % 100_000, R_DEL)
    taus = np.array([m.alarm_time_from_signal(m.OracleCUSUM(sc.llr), simulate(dist, kind, H_DEL, s, nu=NU)[2], h)
                     for s in seeds])
    return dist, kind, "Oracle", taus


def stage_evaluate(budget_s=6600):
    t0 = time.time()
    cal = json.load(open(f"{OUT}/calibration.json"))
    jobs, ojobs = [], []
    for d in DISTS:
        for k in CHANGES:
            for nm in METHODS:
                f = f"{OUT}/cells/{d}|{k}|{nm}.csv".replace(" ", "_")
                if not os.path.exists(f):
                    jobs.append((d, k, nm, cal["thr_okc"][d] if nm == "OKC" else cal["thr"][nm]))
            f = f"{OUT}/cells/{d}|{k}|Oracle.csv".replace(" ", "_")
            if k.startswith("shift") and not os.path.exists(f):
                ojobs.append((d, k, cal["target"]))
    print(f"{len(jobs)} method-cells and {len(ojobs)} oracle cells to run", flush=True)
    with Pool(NPROC) as pool:
        it = pool.imap_unordered(_cell_job, jobs)
        it2 = pool.imap_unordered(_oracle_job, ojobs)
        for res in _chain(it, it2):
            d, k, nm, taus = res
            s = m._cond_delay(taus, NU, H_DEL)
            pd.DataFrame([dict(distribution=d, change=k, method=nm, **s)]).to_csv(
                f"{OUT}/cells/{d}|{k}|{nm}.csv".replace(" ", "_"), index=False)
            print(f"  {d:12s} {k:16s} {nm:13s} trunc={s['trunc_delay']:.1f}  [{time.time()-t0:.0f}s]", flush=True)
            if time.time() - t0 > budget_s:
                print("time budget reached; rerun 'evaluate' to resume", flush=True)
                pool.terminate()
                return
    print(f"evaluation complete in {time.time()-t0:.0f}s", flush=True)


def _chain(*its):
    for it in its:
        yield from it


def stage_collect():
    fs = sorted(os.listdir(f"{OUT}/cells"))
    df = pd.concat([pd.read_csv(f"{OUT}/cells/{f}") for f in fs], ignore_index=True)
    df.to_csv(f"{OUT}/delays_all.csv", index=False)
    print(len(df), "rows")


if __name__ == "__main__":
    {"calibrate": stage_calibrate, "evaluate": stage_evaluate, "collect": stage_collect}[sys.argv[1]]()
