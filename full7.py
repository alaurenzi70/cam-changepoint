"""CPM with the Cramer-von Mises statistic (Ross & Adams 2012) on the same paths, seeds and
common target as the main study (n=800 and n=400) and the burn-in study (n=100, 200).
Distribution-free: calibrated once on normal data per n, checked on exponential data.
   CAM_NBURN=800 CAM_OUT=results_full      python full7.py main
   CAM_NBURN=400 CAM_OUT=results_full_n400 python full7.py main
                                            python full7.py burnin
Writes results_cvm/<n>/{calibration.json, cells/*.csv}; `collect` merges into results_cvm/delays_all.csv."""
import json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd
import cam_grid6 as m
import full as F
from cpm_cvm import CPMCvM

NAME = "cpm-CvM"
F.METHODS[NAME] = ("x", lambda xb, s: CPMCvM(xb))
OUT = "results_cvm"


def _cal(seed):
    return m.compute_detector_trajectory(CPMCvM(F.simulate("Normal", None, F.H_CAL, seed)[1]),
                                         F.simulate("Normal", None, F.H_CAL, seed)[2])


def _cal_path(job):
    dist, seed = job
    _, xb, xm = F.simulate(dist, None, F.H_CAL, seed)
    return dist, m.compute_detector_trajectory(CPMCvM(xb), xm)


def stage_main():
    n = F.N_BURN
    t0 = time.time()
    d = f"{OUT}/{n}"
    os.makedirs(f"{d}/cells", exist_ok=True)
    fc = f"{d}/calibration.json"
    if os.path.exists(fc):
        thr = json.load(open(fc))["threshold"]
    else:
        target = json.load(open(f"{F.OUT}/calibration.json"))["target"]
        jobs = [("Normal", s) for s in m.make_seed_sequence(910_000, F.R_CAL)]
        jobs += [("Exponential", s) for s in m.make_seed_sequence(930_000, F.R_CHECK)]
        with Pool(F.NPROC) as pool:
            res = pool.map(_cal_path, jobs, chunksize=10)
        trN = np.vstack([t for dd, t in res if dd == "Normal"])
        trE = np.vstack([t for dd, t in res if dd == "Exponential"])
        thr = F.calibrate_thr(trN, target, F.H_CAL)
        json.dump(dict(target=target, threshold=thr,
                       ARL_normal=m._arl_cens_from_trajs(trN, thr, F.H_CAL)[0],
                       ARL_exponential_check=m._arl_cens_from_trajs(trE, thr, F.H_CAL)[0]), open(fc, "w"), indent=1)
        print(f"n={n} calibrated: {open(fc).read()} [{time.time()-t0:.0f}s]", flush=True)
    jobs = [(dd, k, NAME, thr) for dd in F.DISTS for k in F.CHANGES
            if not os.path.exists(f"{d}/cells/{dd}|{k}.csv".replace(" ", "_"))]
    with Pool(F.NPROC) as pool:
        for dd, k, nm, taus in pool.imap_unordered(F._cell_job, jobs):
            s = m._cond_delay(taus, F.NU, F.H_DEL)
            pd.DataFrame([dict(n_burn=n, distribution=dd, change=k, method=nm, **s)]).to_csv(
                f"{d}/cells/{dd}|{k}.csv".replace(" ", "_"), index=False)
            print(f"  n={n} {dd} {k}: {s['trunc_delay']:.1f} miss={s['P_miss']:.3f} [{time.time()-t0:.0f}s]", flush=True)


# ---------------------------------------------------------------- burn-in study (n = 100, 200)
def _bcal(job):
    import full2 as G
    n, seed = job
    _, xb, xm = G.simulate_n("Normal", None, G.BURN_HCAL, seed, None, n)
    return n, m.compute_detector_trajectory(CPMCvM(xb), xm)


def _bcell(job):
    import full2 as G
    n, dist, kind, thr = job
    seeds = m.make_seed_sequence(80_000 + zlib.crc32(f"{dist}|{kind}|{n}".encode()) % 100_000, G.BURN_REPS)
    taus = []
    for s in seeds:
        _, xb, xm = G.simulate_n(dist, kind, F.H_DEL, s, F.NU, n)
        taus.append(m.alarm_time_from_signal(CPMCvM(xb), xm, thr))
    return n, dist, kind, m._cond_delay(np.array(taus), F.NU, F.H_DEL)


def stage_burnin():
    import full2 as G
    t0 = time.time()
    cal = json.load(open("results_full2/burnin/calibration.json"))
    thr = {}
    with Pool(F.NPROC) as pool:
        for n in (100, 200):
            d = f"{OUT}/{n}"
            os.makedirs(f"{d}/cells", exist_ok=True)
            fc = f"{d}/calibration.json"
            if os.path.exists(fc):
                thr[n] = json.load(open(fc))["threshold"]; continue
            res = pool.map(_bcal, [(n, s) for s in m.make_seed_sequence(990_000, G.BURN_RCAL)], chunksize=10)
            tr = np.vstack([t for _, t in res])
            tg = cal[str(n)]["target"]
            thr[n] = F.calibrate_thr(tr, tg, G.BURN_HCAL)
            json.dump(dict(target=tg, threshold=thr[n], realised=m._arl_cens_from_trajs(tr, thr[n], G.BURN_HCAL)[0]),
                      open(fc, "w"), indent=1)
            print(f"n={n}: threshold {thr[n]:.3f} [{time.time()-t0:.0f}s]", flush=True)
        jobs = [(n, dd, k, thr[n]) for n in (100, 200) for dd, k in G.BURN_CASES
                if not os.path.exists(f"{OUT}/{n}/cells/{dd}|{k}.csv".replace(" ", "_"))]
        for n, dd, k, s in pool.imap_unordered(_bcell, jobs):
            pd.DataFrame([dict(n_burn=n, distribution=dd, change=k, method=NAME, **s)]).to_csv(
                f"{OUT}/{n}/cells/{dd}|{k}.csv".replace(" ", "_"), index=False)
            print(f"  n={n} {dd} {k}: {s['trunc_delay']:.1f} [{time.time()-t0:.0f}s]", flush=True)


def stage_collect():
    rows = []
    for n in (100, 200, 400, 800):
        d = f"{OUT}/{n}/cells"
        if os.path.isdir(d):
            rows += [pd.read_csv(f"{d}/{f}") for f in os.listdir(d)]
    pd.concat(rows).to_csv(f"{OUT}/delays_all.csv", index=False)
    print(len(rows))


if __name__ == "__main__":
    {"main": stage_main, "burnin": stage_burnin, "collect": stage_collect}[sys.argv[1]]()
