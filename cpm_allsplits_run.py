"""Robustness check: CPM-Lepage and CPM-CvM with package splits (whole sequence), recalibrated to the common
target (n = 800), on the main-study grid with the same paths and seeds."""
import json, os, time
os.environ.setdefault("CAM_NBURN", "800")
from multiprocessing import Pool
import numpy as np, pandas as pd
import cam_grid6 as m
import full as F
from cpm_allsplits import LepageAll, CvMAll
F.METHODS["Lepage-all"] = ("x", lambda xb, s: LepageAll(xb))
F.METHODS["CvM-all"] = ("x", lambda xb, s: CvMAll(xb))
OUT = "results_cpm_allsplits"; os.makedirs(OUT, exist_ok=True)
NEW = ["Lepage-all", "CvM-all"]

def _cal(job):
    nm, s = job
    return nm, F.run_traj(nm, F.simulate("Normal", None, F.H_CAL, s), s)

if __name__ == "__main__":
    t0 = time.time(); target = json.load(open("results_full/calibration.json"))["target"]
    with Pool(2) as pool:
        res = pool.map(_cal, [(nm, s) for nm in NEW for s in m.make_seed_sequence(910_000, 1500)], chunksize=10)
        thr = {nm: F.calibrate_thr(np.vstack([t for a, t in res if a == nm]), target, F.H_CAL) for nm in NEW}
        json.dump(thr, open(f"{OUT}/thr.json", "w")); print(thr, f"[{time.time()-t0:.0f}s]", flush=True)
        rows = []
        for d, k, nm, taus in pool.imap_unordered(F._cell_job, [(d, k, nm, thr[nm]) for d in F.DISTS for k in F.CHANGES for nm in NEW]):
            rows.append(dict(distribution=d, change=k, method=nm, **m._cond_delay(taus, F.NU, F.H_DEL)))
            print(d, k, nm, round(rows[-1]["trunc_delay"], 1), f"[{time.time()-t0:.0f}s]", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/delays.csv", index=False)
