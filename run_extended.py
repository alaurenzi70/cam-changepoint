"""Extended grid of Section 5.4: 36 scenarios (9 changes x 4 in-control laws) with small, composite and shape
changes, for CAM, BR-mix, CPM-Lepage, CPM-CvM and OKC. Thresholds are those of the main study
(results_full*/calibration.json, results_cvm/<n>/calibration.json); paths and seeds follow the main-study convention.

   CAM_NBURN=800 python run_extended.py                       -> results_extended/ext_n800.csv
   CAM_NBURN=400 CAM_OKC_B=25 CAM_OKC_N=15 python run_extended.py   -> results_extended/ext_n400.csv
Options: REPS (default 1000), KINDS (comma-separated subset of the changes), METH (subset of the methods)."""
import json, os, sys, time, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np, pandas as pd
import cam_grid6 as m, full as F
from cpm_cvm import CPMCvM
_orig = F.apply_change
def apply_change(kind, r, x, mu, sd):
    if kind == "shift +0.25sd": return x + 0.25 * sd
    if kind == "scale x1.25": return mu + 1.25 * (x - mu)
    if kind == "scale x0.8": return mu + 0.8 * (x - mu)
    if kind == "outliers 10% x3":
        k_ = r.random(len(x)) < 0.10; y = x.copy(); y[k_] = mu + 3 * (x[k_] - mu); return y
    if kind == "loc+scale": return mu + 1.5 * (x - mu) + 0.5 * sd
    if kind == "loc+scale down": return mu + 0.7 * (x - mu) + 0.5 * sd
    if kind == "loc+mild scale": return mu + 1.25 * (x - mu) + 0.25 * sd
    if kind == "shape Laplace": return mu + sd * r.laplace(0, 1 / np.sqrt(2), len(x))
    if kind == "shape Uniform": return mu + sd * r.uniform(-np.sqrt(3), np.sqrt(3), len(x))
    return _orig(kind, r, x, mu, sd)
F.apply_change = apply_change
F.METHODS["cpm-CvM"] = ("x", lambda xb, s: CPMCvM(xb))
REF = "results_full" if F.N_BURN == 800 else f"results_full_n{F.N_BURN}"
cal = json.load(open(f"{REF}/calibration.json"))
THR = dict(cal["thr"]); THR["cpm-CvM"] = json.load(open(f"results_cvm/{F.N_BURN}/calibration.json"))["threshold"]
ALL_KINDS = ["loc+scale", "loc+mild scale", "loc+scale down", "shape Laplace", "shape Uniform",
             "shift +0.25sd", "scale x1.25", "scale x0.8", "outliers 10% x3"]
KINDS = os.environ.get("KINDS", ",".join(ALL_KINDS)).split(",")
METH = os.environ.get("METH", "CAM-4,B&R mixture,cpm-Lepage,cpm-CvM,OKC").split(",")
R = int(os.environ.get("REPS", 1000))
OUTF = os.environ.get("OUTF", f"results_extended/ext_n{F.N_BURN}.csv")
def thr(nm, d): return cal["thr_okc"][d] if nm == "OKC" else THR[nm]
def job(args):
    d, k = args
    seeds = m.make_seed_sequence(60_000 + zlib.crc32(f"{d}|{k}".encode()) % 100_000, R)
    out = {nm: [] for nm in METH}
    for s in seeds:
        path = F.simulate(d, k, F.H_DEL, s, nu=F.NU)
        for nm in METH: out[nm].append(F.run_alarm(nm, path, s, thr(nm, d)))
    return [dict(distribution=d, change=k, method=nm, **m._cond_delay(np.array(t), F.NU, F.H_DEL)) for nm, t in out.items()]
if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUTF) or ".", exist_ok=True)
    t0 = time.time(); rows = []
    with Pool(F.NPROC) as p:
        for r in p.imap_unordered(job, [(d, k) for d in F.DISTS for k in KINDS]):
            rows += r; print(r[0]["distribution"], r[0]["change"], {x["method"]: round(x["trunc_delay"], 1) for x in r}, f"[{time.time()-t0:.0f}s]", flush=True)
            pd.DataFrame(rows).to_csv(OUTF, index=False)
