"""(1) In-control alarm curves P0(tau <= m), m = 1..2500, at the thresholds of the main study (n = 800);
(2) a second calibration, to the conventional in-control ARL 500, and the delays in 12 scenarios
    (normal and exponential data, the six changes of the main study).
   python full9.py traj | curves | arl500 | collect"""
import json, os, sys, time, zlib
os.environ.setdefault("CAM_NBURN", "800")
from multiprocessing import Pool
import numpy as np, pandas as pd
import cam_grid6 as m
import full as F
from cpm_cvm import CPMCvM
from pilot2 import OKCStable

OUT = "results_curves"
os.makedirs(f"{OUT}/cells", exist_ok=True)
H, R = 2500, 1000
F.METHODS["cpm-CvM"] = ("x", lambda xb, s: CPMCvM(xb))
METH = ["CAM-4", "CAM", "B&R mixture", "cpm-Lepage", "cpm-CvM", "OKC"]
cal = json.load(open("results_full/calibration.json"))
THR = dict(cal["thr"]); THR["cpm-CvM"] = json.load(open("results_cvm/800/calibration.json"))["threshold"]


def _traj(job):
    nm, dist, s = job
    path = F.simulate(dist, None, H, s)
    return nm, dist, F.run_traj(nm, path, s).astype(np.float32)


def stage_traj():
    t0 = time.time()
    jobs = [(nm, "Normal", s) for nm in METH for s in m.make_seed_sequence(150_000, R)]
    jobs += [("OKC", "Exponential", s) for s in m.make_seed_sequence(160_000, R)]
    with Pool(F.NPROC) as pool:
        res = pool.map(_traj, jobs, chunksize=10)
    for nm in METH:
        np.save(f"{OUT}/traj_{nm.replace(' ', '_').replace('&', '')}_Normal.npy", np.vstack([t for a, d, t in res if a == nm and d == "Normal"]))
    np.save(f"{OUT}/traj_OKC_Exponential.npy", np.vstack([t for a, d, t in res if a == "OKC" and d == "Exponential"]))
    print(f"trajectories done [{time.time()-t0:.0f}s]", flush=True)


def load(nm, dist="Normal"):
    return np.load(f"{OUT}/traj_{nm.replace(' ', '_').replace('&', '')}_{dist}.npy")


def first_alarm(tr, h):
    hit = tr >= h
    return np.where(hit.any(1), hit.argmax(1) + 1, np.inf)


def stage_curves():
    mg = np.unique(np.round(np.logspace(0, np.log10(H), 200)).astype(int))
    rows = []
    for nm in METH:
        thr = cal["thr_okc"]["Normal"] if nm == "OKC" else THR[nm]
        tau = first_alarm(load(nm), thr)
        for mm in mg:
            rows.append(dict(method=nm, m=mm, P=float(np.mean(tau <= mm))))
    pd.DataFrame(rows).to_csv(f"{OUT}/curves.csv", index=False)
    print(pd.DataFrame(rows).pivot(index="m", columns="method", values="P").iloc[::25])


def arl_untrunc(tr, h):
    tau = first_alarm(tr, h)
    return np.minimum(tau, H).sum() / max(np.isfinite(tau).sum(), 1)


def thr500(tr):
    lo, hi = float(tr.min()), float(tr.max()) + 1
    for _ in range(70):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if arl_untrunc(tr, mid) < 500 else (lo, mid)
    return hi


CASES = [(d, k) for d in ("Normal", "Exponential") for k in F.CHANGES]


def _cell(job):
    dist, kind, nm, thr = job
    seeds = m.make_seed_sequence(60_000 + zlib.crc32(f"{dist}|{kind}".encode()) % 100_000, F.R_DEL)
    taus = np.array([F.run_alarm(nm, F.simulate(dist, kind, F.H_DEL, s, nu=F.NU), s, thr) for s in seeds])
    return dist, kind, nm, m._cond_delay(taus, F.NU, F.H_DEL)


def stage_arl500():
    t0 = time.time()
    fc = f"{OUT}/thr500.json"
    if os.path.exists(fc):
        th = json.load(open(fc))
    else:
        th = {nm: thr500(load(nm)) for nm in METH}
        th["OKC|Exponential"] = thr500(load("OKC", "Exponential"))
        json.dump(th, open(fc, "w"), indent=1)
    print(th, flush=True)
    jobs = [(d, k, nm, th["OKC|Exponential"] if (nm == "OKC" and d == "Exponential") else th[nm])
            for d, k in CASES for nm in METH
            if not os.path.exists(f"{OUT}/cells/{d}|{k}|{nm}.csv".replace(" ", "_"))]
    with Pool(F.NPROC) as pool:
        for d, k, nm, s in pool.imap_unordered(_cell, jobs):
            pd.DataFrame([dict(distribution=d, change=k, method=nm, **s)]).to_csv(f"{OUT}/cells/{d}|{k}|{nm}.csv".replace(" ", "_"), index=False)
            print(d, k, nm, round(s["trunc_delay"], 1), f"[{time.time()-t0:.0f}s]", flush=True)


def stage_collect():
    pd.concat([pd.read_csv(f"{OUT}/cells/{f}") for f in os.listdir(f"{OUT}/cells")]).to_csv(f"{OUT}/delays500.csv", index=False)


if __name__ == "__main__":
    {"traj": stage_traj, "curves": stage_curves, "arl500": stage_arl500, "collect": stage_collect}[sys.argv[1]]()
