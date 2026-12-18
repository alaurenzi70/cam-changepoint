"""Ablations and a sequential-rank competitor, on the main-study grid (same paths and seeds).
  CAM-fixed : the four CAM initial bets, averaged e-CUSUMs, no adaptive stage.
  BR-rich   : Bhattacharyya-Ramdas restarted mixture (max form, unit weights, uniform prior) over a Beta(a,b)
              class with a,b in {0.3,0.5,1,2,4} minus the uniform: monotone, U-shaped and central bets.
  SR-CUSUM  : sequential-rank CUSUM on u_t (the conformal p-value) with van der Waerden scores for location,
              z = Phi^{-1}(u), and z^2 for dispersion: max of four one-sided CUSUMs on z and (z^2-1)/sqrt 2,
              reference value k = 0.25 (McDonald 1990; Hackl & Ledolter 1991).
   CAM_NBURN=800 CAM_OUT=results_full python ablation.py ; CAM_NBURN=400 CAM_OUT=results_full_n400 python ablation.py"""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.special import betaln, ndtri
import cam_grid6 as m
import full as F
from pilot2 import CAMMulti, CAMU, CAMCenter

AB = [(a, b) for a in (0.3, 0.5, 1, 2, 4) for b in (0.3, 0.5, 1, 2, 4) if not (a == 1 and b == 1)]
A = np.array([x[0] for x in AB], float); B = np.array([x[1] for x in AB], float)
LB = betaln(A, B)


class BRRich:
    def __init__(self):
        self.L = np.empty((0, len(AB)))

    def step(self, p):
        q = min(max(p, 1e-12), 1 - 1e-12)
        lf = (A - 1) * math.log(q) + (B - 1) * math.log1p(-q) - LB
        L = np.vstack([self.L + lf, lf[None, :]])
        mx = L.max(axis=1)
        logmix = mx + np.log(np.exp(L - mx[:, None]).mean(axis=1))
        z = float(np.exp(min(logmix.max(), 700.0)))
        self.L = L[mx > 0.0]
        return z


class SRCUSUM:
    def __init__(self, k=0.25):
        self.k, self.S = k, np.zeros(4)

    def step(self, p):
        z = float(ndtri(min(max(1.0 - p, 1e-12), 1 - 1e-12)))   # large x -> small p -> large z
        d = (z * z - 1.0) / math.sqrt(2.0)
        inc = np.array([z, -z, d, -d]) - self.k
        self.S = np.maximum(0.0, self.S + inc)
        return float(self.S.max())


class CAMFixed(CAMMulti):
    def __init__(self, gamma):
        super().__init__(gamma, [lambda g, C=C: C(g, gamma0=np.inf) for C in (m.CAMCUSUM, m.CAMLargePCUSUM, CAMU, CAMCenter)])


NEW = {"CAM-fixed": ("p", lambda xb, s: CAMFixed(200.0)),
       "BR-rich": ("p", lambda xb, s: BRRich()),
       "SR-CUSUM": ("p", lambda xb, s: SRCUSUM())}
F.METHODS.update(NEW)
OUT = f"results_ablation/{F.N_BURN}"
os.makedirs(f"{OUT}/cells", exist_ok=True)


def _cal(job):
    nm, s = job
    return nm, F.run_traj(nm, F.simulate("Normal", None, F.H_CAL, s), s)


if __name__ == "__main__":
    t0 = time.time()
    target = json.load(open(f"{F.OUT}/calibration.json"))["target"]
    fc = f"{OUT}/calibration.json"
    with Pool(F.NPROC) as pool:
        if os.path.exists(fc):
            thr = json.load(open(fc))
        else:
            res = pool.map(_cal, [(nm, s) for nm in NEW for s in m.make_seed_sequence(910_000, 1500)], chunksize=10)
            thr = {nm: F.calibrate_thr(np.vstack([t for a, t in res if a == nm]), target, F.H_CAL) for nm in NEW}
            json.dump(thr, open(fc, "w"), indent=1)
        print("thresholds", thr, f"[{time.time()-t0:.0f}s]", flush=True)
        jobs = [(d, k, nm, thr[nm]) for d in F.DISTS for k in F.CHANGES for nm in NEW
                if not os.path.exists(f"{OUT}/cells/{d}|{k}|{nm}.csv".replace(" ", "_"))]
        for d, k, nm, taus in pool.imap_unordered(F._cell_job, jobs):
            s = m._cond_delay(taus, F.NU, F.H_DEL)
            pd.DataFrame([dict(n_burn=F.N_BURN, distribution=d, change=k, method=nm, **s)]).to_csv(
                f"{OUT}/cells/{d}|{k}|{nm}.csv".replace(" ", "_"), index=False)
            print(f"  {d} {k} {nm}: {s['trunc_delay']:.1f} [{time.time()-t0:.0f}s]", flush=True)
    pd.concat([pd.read_csv(f"{OUT}/cells/{f}") for f in os.listdir(f"{OUT}/cells")]).to_csv(f"{OUT}/delays_all.csv", index=False)
