"""Sensorless Drive Diagnosis (UCI): semi-real benchmark. In-control stream from motor class a, from time nu=100
observations from class b, one sensor variable j. 60 (j,a,b) combinations with two-sample KS in [0.1,0.4] (seed 2026).
Rows sampled without replacement within class. Distribution-free methods use the thresholds of the main study;
OKC is calibrated on bootstrap in-control streams of class a (its threshold depends on F0).
Data: Sensorless_drive_diagnosis.txt from the UCI repository (Bator 2013, doi:10.24432/C5VP5F); set SDD_DATA to its path.
   SDD_DATA=... CAM_NBURN=800 python run_sensor.py
   SDD_DATA=... CAM_NBURN=400 CAM_OKC_B=25 CAM_OKC_N=15 python run_sensor.py
Outputs in results_sensor/: combos.json (the 60 triples) and n<n>/{okc_thr.json, delays.csv}."""
import os, sys, json, time, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import ks_2samp
import cam_grid6 as m, full as F
from cpm_cvm import CPMCvM
F.METHODS["cpm-CvM"] = ("x", lambda xb, s: CPMCvM(xb))
N = F.N_BURN; NU, H = F.NU, F.H_DEL
R = int(os.environ.get("REPS", 200)); RC = int(os.environ.get("RCAL", 300))
OUT = f"results_sensor/n{N}"; os.makedirs(OUT, exist_ok=True)
X = np.loadtxt(os.environ.get("SDD_DATA", "Sensorless_drive_diagnosis.txt")); cls = X[:, -1].astype(int)
REF = "results_full" if N == 800 else f"results_full_n{N}"
cal = json.load(open(f"{REF}/calibration.json"))
THR = {k: cal["thr"][k] for k in ["CAM-4", "B&R mixture", "cpm-Lepage"]}
THR["cpm-CvM"] = json.load(open(f"results_cvm/{N}/calibration.json"))["threshold"]
METH = ["CAM-4", "B&R mixture", "cpm-Lepage", "cpm-CvM", "OKC"]
def combos():
    f = "results_sensor/combos.json"
    if os.path.exists(f): return json.load(open(f))
    rows = []
    for j in range(48):
        for a in range(1, 12):
            xa = X[cls == a, j]
            for b in range(1, 12):
                if a == b: continue
                ks = ks_2samp(xa, X[cls == b, j]).statistic
                if 0.1 <= ks <= 0.4: rows.append((j, a, b, float(ks)))
    rng = np.random.default_rng(2026); idx = rng.choice(len(rows), 60, replace=False)
    sel = [rows[i] for i in sorted(idx)]; json.dump(dict(n_eligible=len(rows), combos=sel), open(f, "w")); return json.load(open(f))
def stream(j, a, b, seed, horizon, nu):
    r = np.random.default_rng(seed)
    xa = X[cls == a, j]; ia = r.choice(len(xa), N + min(nu - 1, horizon), replace=False)
    xb_, x0 = xa[ia[:N]], xa[ia[N:]]
    if b is None: xm = x0
    else:
        xbb = X[cls == b, j]; x1 = xbb[r.choice(len(xbb), horizon - (nu - 1), replace=False)]; xm = np.concatenate([x0, x1])
    return m.online_conformal_pvalues(xb_, xm, r), xb_, xm
def cal_okc(ja):
    j, a = ja
    seeds = m.make_seed_sequence(900_000 + 97 * j + a, RC)
    tr = np.vstack([F.run_traj("OKC", stream(j, a, None, s, F.H_CAL, F.H_CAL + 1), s) for s in seeds])
    return (j, a, F.calibrate_thr(tr, cal["target"], F.H_CAL))
def cell(args):
    j, a, b, ks, thr_okc = args
    seeds = m.make_seed_sequence(70_000 + zlib.crc32(f"{j}|{a}|{b}".encode()) % 100_000, R)
    out = {nm: [] for nm in METH}
    for s in seeds:
        path = stream(j, a, b, s, H, NU)
        for nm in METH: out[nm].append(F.run_alarm(nm, path, s, thr_okc if nm == "OKC" else THR[nm]))
    return [dict(var=j, a=a, b=b, ks=ks, method=nm, **m._cond_delay(np.array(t), NU, H)) for nm, t in out.items()]
if __name__ == "__main__":
    t0 = time.time(); C = combos(); print("eligible", C["n_eligible"], flush=True)
    pairs = sorted({(c[0], c[1]) for c in C["combos"]})
    fo = f"{OUT}/okc_thr.json"
    if os.path.exists(fo): TO = {tuple(map(int, k.split("_"))): v for k, v in json.load(open(fo)).items()}
    else:
        with Pool(F.NPROC) as p: TO = {(j, a): t for j, a, t in p.map(cal_okc, pairs)}
        json.dump({f"{j}_{a}": t for (j, a), t in TO.items()}, open(fo, "w"))
    print("okc calibrated", len(pairs), f"[{time.time()-t0:.0f}s]", flush=True)
    rows = []
    with Pool(F.NPROC) as p:
        for r in p.imap_unordered(cell, [(j, a, b, ks, TO[(j, a)]) for j, a, b, ks in C["combos"]]):
            rows += r; pd.DataFrame(rows).to_csv(f"{OUT}/delays.csv", index=False)
            print(len(rows) // len(METH), {x["method"]: round(x["trunc_delay"], 1) for x in r}, f"[{time.time()-t0:.0f}s]", flush=True)
