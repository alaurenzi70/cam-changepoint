"""OKC in the burn-in sensitivity study: blocks scaled to the reference size.
n=100: B_max=10, N=8 ; n=200: B_max=20, N=8 ; n=400: B_max=25, N=15  (n=800 -> main study, 50x15).
Target ARL for each n = the one used for the other methods (results_full2/burnin/calibration.json)."""
import json, os, sys, time, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd
import cam_grid6 as m
import full as F, full2 as G
from pilot2 import OKCStable

BLOCKS = {100: (10, 8), 200: (20, 8), 400: (25, 15)}
OUT = "results_full2/burnin"


def _cal(job):
    n, dist, seed = job
    B, N = BLOCKS[n]
    _, xb, xm = G.simulate_n(dist, None, G.BURN_HCAL, seed, None, n)
    return n, dist, m.compute_detector_trajectory(OKCStable(xb, B_max=B, n_blk=N, seed=seed), xm)


def _eval(job):
    n, dist, kind, thr = job
    B, N = BLOCKS[n]
    seeds = m.make_seed_sequence(80_000 + zlib.crc32(f"{dist}|{kind}|{n}".encode()) % 100_000, G.BURN_REPS)
    taus = []
    for s in seeds:
        _, xb, xm = G.simulate_n(dist, kind, F.H_DEL, s, F.NU, n)
        taus.append(m.alarm_time_from_signal(OKCStable(xb, B_max=B, n_blk=N, seed=s), xm, thr))
    return n, dist, kind, m._cond_delay(np.array(taus), F.NU, F.H_DEL)


if __name__ == "__main__":
    t0 = time.time()
    cal = json.load(open(f"{OUT}/calibration.json"))
    fcal = f"{OUT}/okc_calibration.json"
    dists = sorted({d for d, _ in G.BURN_CASES})
    if os.path.exists(fcal):
        thr = json.load(open(fcal))
    else:
        jobs = [(n, d, s) for n in BLOCKS for d in dists
                for s in m.make_seed_sequence(995_000 + zlib.crc32(f"{d}{n}".encode()) % 1000, G.BURN_RCAL)]
        with Pool(F.NPROC) as pool:
            res = pool.map(_cal, jobs, chunksize=10)
        thr = {}
        for n in BLOCKS:
            for d in dists:
                tr = np.vstack([t for n_, d_, t in res if n_ == n and d_ == d])
                h = F.calibrate_thr(tr, cal[str(n)]["target"], G.BURN_HCAL)
                thr[f"{n}|{d}"] = dict(threshold=h, realised_ARL=m._arl_cens_from_trajs(tr, h, G.BURN_HCAL)[0],
                                       target=cal[str(n)]["target"])
        json.dump(thr, open(fcal, "w"), indent=1)
        print("OKC calibration", json.dumps(thr), f"[{time.time()-t0:.0f}s]", flush=True)
    jobs = [(n, d, k, thr[f"{n}|{d}"]["threshold"]) for n in BLOCKS for d, k in G.BURN_CASES
            if not os.path.exists(f"{OUT}/{n}|{d}|{k}|OKC.csv".replace(" ", "_"))]
    with Pool(F.NPROC) as pool:
        for n, d, k, s in pool.imap_unordered(_eval, jobs):
            pd.DataFrame([dict(n_burn=n, distribution=d, change=k, method="OKC", target_ARL=cal[str(n)]["target"], **s)]).to_csv(
                f"{OUT}/{n}|{d}|{k}|OKC.csv".replace(" ", "_"), index=False)
            print(f"  n={n} {d} {k}: trunc={s['trunc_delay']:.1f} [{time.time()-t0:.0f}s]", flush=True)
    print(f"done [{time.time()-t0:.0f}s]")
