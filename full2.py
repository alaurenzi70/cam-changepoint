"""
Complementary experiments for the CAM-4 paper (after full.py).

  python full2.py incontrol  -> results_full2/incontrol_*.csv   (Fig. 1-2 with CAM-4)
  python full2.py late       -> results_full2/late/*.csv        (late changepoints, Fig. 4)
  python full2.py burnin     -> results_full2/burnin/*.csv      (burn-in sensitivity)
  python full2.py collect

All stages resumable (one CSV per cell). Same detectors as full.py.
"""
import json, os, sys, time, zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

import cam_grid6 as m
import full as F

OUT = "results_full2"
for d in ("late", "burnin"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
NPROC = os.cpu_count() or 2
GAMMA = F.GAMMA


def simulate_n(dist, kind, horizon, seed, nu, n):
    sample, mu, sd = F.spec(dist)
    rng = np.random.default_rng(seed)
    xb = sample(rng, n)
    n_pre = horizon if nu is None else min(nu - 1, horizon)
    x0 = sample(rng, n_pre)
    x1 = sample(rng, horizon - n_pre)
    if kind is not None and len(x1):
        x1 = F.apply_change(kind, rng, x1, mu, sd)
    xm = np.concatenate([x0, x1])
    return m.online_conformal_pvalues(xb, xm, rng), xb, xm


def _sig(name, path):
    ps, xb, xm = path
    return ps if F.METHODS[name][0] == "p" else xm


# ---------------------------------------------------------------------------
# 1. In-control behaviour at the NOMINAL design threshold gamma = 200
# ---------------------------------------------------------------------------
IC_METHODS = ["CAM", "CAM-4"]


def _ic_curve_job(job):
    name, seed = job
    path = simulate_n("Normal", None, 600, seed, None, F.N_BURN)
    return name, m.alarm_time_from_signal(F.METHODS[name][1](path[1], seed), _sig(name, path), GAMMA)


def _ic_arl_job(job):
    name, dist, seed, thr = job
    path = simulate_n(dist, None, 2000, seed, None, F.N_BURN)
    if name == "GaussianCUSUM":
        _, mu, sd = F.spec(dist)
        det = m.GaussianCUSUM(mu, sd, 0.5)
        return name, dist, m.alarm_time_from_signal(det, path[2], thr)
    return name, dist, m.alarm_time_from_signal(F.METHODS[name][1](path[1], seed), _sig(name, path), thr)


def _ic_traj_job(job):
    name, seed = job
    path = simulate_n("Normal", None, 2000, seed, None, F.N_BURN)
    if name == "GaussianCUSUM":
        return name, m.compute_detector_trajectory(m.GaussianCUSUM(0.0, 1.0, 0.5), path[2])
    return name, m.compute_detector_trajectory(F.METHODS[name][1](path[1], seed), _sig(name, path))


def stage_incontrol():
    t0 = time.time()
    f = f"{OUT}/incontrol_curve.csv"
    if not os.path.exists(f):
        seeds = m.make_seed_sequence(1000, 4000)
        with Pool(NPROC) as pool:
            res = pool.map(_ic_curve_job, [(nm, s) for nm in IC_METHODS for s in seeds], chunksize=50)
        mg = np.arange(1, 601)
        rows = []
        for nm in IC_METHODS:
            taus = np.array([t for n_, t in res if n_ == nm])
            for mm, v in zip(mg, m.empirical_alarm_cdf(taus, mg)):
                rows.append(dict(method=nm, m=mm, P_alarm_by_m=v,
                                 bound=min(1.0, (2 if nm == "CAM" else 4) * mm / GAMMA)))
        pd.DataFrame(rows).to_csv(f, index=False)
        print(f"curve done [{time.time()-t0:.0f}s]", flush=True)
    f = f"{OUT}/incontrol_arl.csv"
    if not os.path.exists(f):
        # thresholds for nominal ARL 200, calibrated once on Normal paths (Gaussian CUSUM: on Normal too)
        names = ["CAM-4", "cpm-Lepage", "GaussianCUSUM"]
        seeds = m.make_seed_sequence(2000, 2000)
        with Pool(NPROC) as pool:
            tr = pool.map(_ic_traj_job, [(nm, s) for nm in names for s in seeds], chunksize=20)
        thr = {nm: F.calibrate_thr(np.vstack([t for n_, t in tr if n_ == nm]), GAMMA, 2000) for nm in names}
        seeds_e = m.make_seed_sequence(5000, 2000)
        jobs = [(nm, d, s, thr[nm]) for nm in names for d in F.DISTS for s in seeds_e]
        with Pool(NPROC) as pool:
            res = pool.map(_ic_arl_job, jobs, chunksize=20)
        df = pd.DataFrame(res, columns=["method", "distribution", "tau"])
        df["tau_c"] = np.where(np.isfinite(df.tau), df.tau, 2000)
        out = df.groupby(["method", "distribution"]).agg(realised_ARL=("tau_c", "mean"),
                                                         ci95=("tau_c", lambda x: 1.96 * x.std() / np.sqrt(len(x)))).reset_index()
        out["nominal_ARL"] = GAMMA
        out["threshold"] = out.method.map(thr)
        out.to_csv(f, index=False)
        print(out.to_string(index=False), f"[{time.time()-t0:.0f}s]", flush=True)


# ---------------------------------------------------------------------------
# 2. Late changepoints (thresholds from full.py calibration, n = 800)
# ---------------------------------------------------------------------------
LATE_NU = [1, 50, 200, 500, 1000]
LATE_CASES = [("Gamma(k=2)", "shift +1sd"), ("Gamma(k=2)", "scale x1.5"), ("Normal", "scale x0.6")]
LATE_METHODS = ["CAM", "CAM-4", "B&R mixture", "cpm-Lepage", "OKC"]
LATE_REPS, LATE_TAIL = 1000, 400


def _late_job(job):
    dist, kind, nu, name, thr = job
    H = nu + LATE_TAIL
    seeds = m.make_seed_sequence(70_000 + zlib.crc32(f"{dist}|{kind}|{nu}".encode()) % 100_000, LATE_REPS)
    taus = []
    for s in seeds:
        path = simulate_n(dist, kind, H, s, nu, F.N_BURN)
        taus.append(m.alarm_time_from_signal(F.METHODS[name][1](path[1], s), _sig(name, path), thr))
    return dist, kind, nu, name, m._cond_delay(np.array(taus), nu, H)


def stage_late(budget_s=6600):
    t0 = time.time()
    cal = json.load(open("results_full/calibration.json"))
    jobs = []
    for d, k in LATE_CASES:
        for nu in LATE_NU:
            for nm in LATE_METHODS:
                f = f"{OUT}/late/{d}|{k}|{nu}|{nm}.csv".replace(" ", "_")
                if not os.path.exists(f):
                    jobs.append((d, k, nu, nm, cal["thr_okc"][d] if nm == "OKC" else cal["thr"][nm]))
    print(f"{len(jobs)} late cells", flush=True)
    with Pool(NPROC) as pool:
        for d, k, nu, nm, s in pool.imap_unordered(_late_job, jobs):
            pd.DataFrame([dict(distribution=d, change=k, nu=nu, method=nm, **s)]).to_csv(
                f"{OUT}/late/{d}|{k}|{nu}|{nm}.csv".replace(" ", "_"), index=False)
            print(f"  {d} {k} nu={nu} {nm}: trunc={s['trunc_delay']:.1f} [{time.time()-t0:.0f}s]", flush=True)
            if time.time() - t0 > budget_s:
                pool.terminate(); print("budget reached; rerun to resume"); return
    print(f"late done [{time.time()-t0:.0f}s]")


# ---------------------------------------------------------------------------
# 3. Burn-in sensitivity: n in {100, 200, 400} (n = 800 is full.py); recalibrated for each n
# ---------------------------------------------------------------------------
BURN_N = [100, 200, 400]
BURN_METHODS = ["CAM", "CAM-4", "B&R mixture", "cpm-Lepage"]   # OKC needs n >= 800 with its default blocks
BURN_CASES = [(d, k) for d in ("Normal", "Exponential")
              for k in ("shift +0.5sd", "shift +1sd", "scale x1.5", "scale x0.6", "outliers 20% x3")]
BURN_RCAL, BURN_HCAL, BURN_REPS = 1500, 2500, 1000
# common target ARL of the burn-in study (realised ARL of CAM-2 at gamma=200 in the original study), fixed
BURN_TARGET = {100: 1600.7633333333333, 200: 1597.6753333333334, 400: 1617.6253333333334}


def _bcal_job(job):
    n, name, seed = job
    path = simulate_n("Normal", None, BURN_HCAL, seed, None, n)
    return n, name, m.compute_detector_trajectory(F.METHODS[name][1](path[1], seed), _sig(name, path))


def _beval_job(job):
    n, dist, kind, name, thr = job
    seeds = m.make_seed_sequence(80_000 + zlib.crc32(f"{dist}|{kind}|{n}".encode()) % 100_000, BURN_REPS)
    taus = []
    for s in seeds:
        path = simulate_n(dist, kind, F.H_DEL, s, F.NU, n)
        taus.append(m.alarm_time_from_signal(F.METHODS[name][1](path[1], s), _sig(name, path), thr))
    return n, dist, kind, name, m._cond_delay(np.array(taus), F.NU, F.H_DEL)


def stage_burnin(budget_s=6600):
    t0 = time.time()
    fcal = f"{OUT}/burnin/calibration.json"
    if os.path.exists(fcal):
        cal = json.load(open(fcal))
    else:
        seeds = m.make_seed_sequence(990_000, BURN_RCAL)
        with Pool(NPROC) as pool:
            res = pool.map(_bcal_job, [(n, nm, s) for n in BURN_N for nm in BURN_METHODS for s in seeds], chunksize=10)
        cal = {}
        for n in BURN_N:
            tr = {nm: np.vstack([t for n_, nm_, t in res if n_ == n and nm_ == nm]) for nm in BURN_METHODS}
            target = BURN_TARGET[n]
            cal[str(n)] = dict(target=target, thr={nm: F.calibrate_thr(tr[nm], target, BURN_HCAL) for nm in BURN_METHODS})
        cal["v2"] = True
        json.dump(cal, open(fcal, "w"), indent=1)
        print("burn-in calibration:", json.dumps(cal), f"[{time.time()-t0:.0f}s]", flush=True)
    jobs = []
    for n in BURN_N:
        for d, k in BURN_CASES:
            for nm in BURN_METHODS:
                f = f"{OUT}/burnin/{n}|{d}|{k}|{nm}.csv".replace(" ", "_")
                if not os.path.exists(f):
                    jobs.append((n, d, k, nm, cal[str(n)]["thr"][nm]))
    print(f"{len(jobs)} burn-in cells", flush=True)
    with Pool(NPROC) as pool:
        for n, d, k, nm, s in pool.imap_unordered(_beval_job, jobs):
            pd.DataFrame([dict(n_burn=n, distribution=d, change=k, method=nm, target_ARL=cal[str(n)]["target"], **s)]).to_csv(
                f"{OUT}/burnin/{n}|{d}|{k}|{nm}.csv".replace(" ", "_"), index=False)
            print(f"  n={n} {d} {k} {nm}: trunc={s['trunc_delay']:.1f} [{time.time()-t0:.0f}s]", flush=True)
            if time.time() - t0 > budget_s:
                pool.terminate(); print("budget reached; rerun to resume"); return
    print(f"burn-in done [{time.time()-t0:.0f}s]")


def stage_collect():
    for d in ("late", "burnin"):
        fs = [f for f in os.listdir(f"{OUT}/{d}") if f.endswith(".csv")]
        if fs:
            pd.concat([pd.read_csv(f"{OUT}/{d}/{f}") for f in fs]).to_csv(f"{OUT}/{d}_all.csv", index=False)
            print(d, len(fs))


if __name__ == "__main__":
    stages = {"incontrol": stage_incontrol, "late": stage_late, "burnin": stage_burnin, "collect": stage_collect}
    for st in sys.argv[1:]:
        stages[st]()
