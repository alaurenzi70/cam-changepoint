"""
Score ablation (referee point): do fixed-class detectors on TWO scores match CAM?

Scores: s1(x) = x (identity) and s2(x) = |x - median(pool)| (dispersion), the median recomputed on the
whole current pool (burn-in + monitoring so far + current point), so the measure is permutation-equivariant.
Detectors (average of e-detectors, K = 4):
  BR-mix-2s : B&R restarted power mixture, small-p and large-p, on both scores
  CAM-2-2s  : CAM components with monotone initial bets (small-p, large-p), on both scores
Each p-value stream is i.i.d. uniform under H0, so each component is valid; the JOINT law of the two streams
depends on F0, so these detectors are calibrated separately for each in-control distribution.

  python full4.py calibrate | evaluate | collect      (env: CAM_NBURN, CAM_OUT as in full.py)
"""
import json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd
import cam_grid6 as m
import full as F

OUT = os.environ.get("CAM_OUT4", f"results_scores_n{F.N_BURN}")
os.makedirs(f"{OUT}/cells", exist_ok=True)
R_CAL4 = int(os.environ.get("CAM_RCAL4", 1500))


def dispersion_pvalues(x_burn, x_mon, rng):
    """Online randomised conformal p-values for the score |x - median(pool)|."""
    pool = np.sort(np.asarray(x_burn, float))
    out = np.empty(len(x_mon))
    u = rng.random(len(x_mon))
    for t, x in enumerate(x_mon):
        pool = np.insert(pool, np.searchsorted(pool, x), x)
        N = len(pool)
        med = 0.5 * (pool[(N - 1) // 2] + pool[N // 2])
        sc = np.abs(pool - med)
        s = abs(x - med)
        gt = np.count_nonzero(sc > s)
        eq = np.count_nonzero(sc == s)
        out[t] = (gt + u[t] * eq) / N
    return out


def simulate2(dist, kind, horizon, seed, nu=None):
    ps, xb, xm = F.simulate(dist, kind, horizon, seed, nu)
    p2 = dispersion_pvalues(xb, xm, np.random.default_rng([seed, 7]))
    return ps, p2, xb, xm


class TwoScore:
    def __init__(self, make_component_pair):
        # components on score 1 and on score 2; each element of the pair is a list of one-sided components
        self.c1 = make_component_pair()
        self.c2 = make_component_pair()

    def step(self, pp):
        p1, p2 = pp
        v = [c.step(p1) for c in self.c1] + [c.step(p2) for c in self.c2]
        return float(np.mean(v))


METHODS4 = {
    "BR-mix-2s": lambda: TwoScore(lambda: [F.BRPruned("small"), F.BRPruned("large")]),
    "CAM-2-2s": lambda: TwoScore(lambda: [m.CAMCUSUM(F.GAMMA), m.CAMLargePCUSUM(F.GAMMA)]),
}


def traj(name, p1, p2):
    det = METHODS4[name]()
    return np.array([det.step((a, b)) for a, b in zip(p1, p2)])


def alarm(name, p1, p2, thr):
    det = METHODS4[name]()
    for t, (a, b) in enumerate(zip(p1, p2)):
        if det.step((a, b)) >= thr:
            return float(t + 1)
    return np.inf


def _cal_job(job):
    dist, seed = job
    p1, p2, _, _ = simulate2(dist, None, F.H_CAL, seed)
    return dist, {nm: traj(nm, p1, p2) for nm in METHODS4}


def stage_calibrate():
    t0 = time.time()
    target = json.load(open(("results_full" if F.N_BURN == 800 else f"results_full_n{F.N_BURN}") + "/calibration.json"))["target"]
    jobs = [(d, s) for d in F.DISTS for s in m.make_seed_sequence(960_000 + zlib.crc32(d.encode()) % 1000, R_CAL4)]
    res = {}
    with Pool(F.NPROC) as pool:
        for i, (d, tr) in enumerate(pool.imap_unordered(_cal_job, jobs, chunksize=4)):
            for nm, v in tr.items():
                res.setdefault((nm, d), []).append(v)
            if i % 500 == 0:
                print(f"  cal {i}/{len(jobs)} [{time.time()-t0:.0f}s]", flush=True)
    thr = {}
    for (nm, d), v in res.items():
        T = np.vstack(v)
        h = F.calibrate_thr(T, target, F.H_CAL)
        thr[f"{nm}|{d}"] = dict(threshold=h, realised=m._arl_cens_from_trajs(T, h, F.H_CAL)[0])
    json.dump(dict(target=target, thr=thr), open(f"{OUT}/calibration.json", "w"), indent=1)
    print(json.dumps(thr, indent=1), f"[{time.time()-t0:.0f}s]", flush=True)


def _cell_job(job):
    dist, kind, thr = job
    seeds = m.make_seed_sequence(60_000 + zlib.crc32(f"{dist}|{kind}".encode()) % 100_000, F.R_DEL)
    taus = {nm: [] for nm in METHODS4}
    for s in seeds:
        p1, p2, _, _ = simulate2(dist, kind, F.H_DEL, s, nu=F.NU)
        for nm in METHODS4:
            taus[nm].append(alarm(nm, p1, p2, thr[f"{nm}|{dist}"]["threshold"]))
    return dist, kind, {nm: m._cond_delay(np.array(v), F.NU, F.H_DEL) for nm, v in taus.items()}


def stage_evaluate():
    t0 = time.time()
    thr = json.load(open(f"{OUT}/calibration.json"))["thr"]
    jobs = [(d, k, thr) for d in F.DISTS for k in F.CHANGES
            if not os.path.exists(f"{OUT}/cells/{d}|{k}.csv".replace(" ", "_"))]
    with Pool(F.NPROC) as pool:
        for d, k, res in pool.imap_unordered(_cell_job, jobs):
            pd.DataFrame([dict(distribution=d, change=k, method=nm, **s) for nm, s in res.items()]).to_csv(
                f"{OUT}/cells/{d}|{k}.csv".replace(" ", "_"), index=False)
            print(f"  {d} {k}: " + ", ".join(f"{nm}={s['trunc_delay']:.1f}" for nm, s in res.items()),
                  f"[{time.time()-t0:.0f}s]", flush=True)


def stage_collect():
    fs = sorted(os.listdir(f"{OUT}/cells"))
    pd.concat([pd.read_csv(f"{OUT}/cells/{f}") for f in fs]).to_csv(f"{OUT}/delays_all.csv", index=False)


if __name__ == "__main__":
    {"calibrate": stage_calibrate, "evaluate": stage_evaluate, "collect": stage_collect}[sys.argv[1]]()
