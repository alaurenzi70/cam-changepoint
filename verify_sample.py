"""Quick check (about 10 minutes on 2 cores): recompute from scratch a sample of stored results and compare.
  - the calibrated threshold of CAM (n = 800);
  - four cells of the main study, three of the extended grid, two triples of the sensor benchmark (if SDD_DATA is set),
    and the first 50 runs of the oracle check of Appendix C.
Every comparison should print 'equal: True'."""
import os, sys, json, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CAM_NBURN", "800")
import numpy as np, pandas as pd
from multiprocessing import Pool
import cam_grid6 as m, full as F
cal = json.load(open("results_full/calibration.json"))
def caltraj(s): return F.run_traj("CAM-4", F.simulate("Normal", None, F.H_CAL, s), s)
def ext_job(a):
    import run_extended as E
    return E.job(a)
def sensor_job(a):
    import run_sensor as S
    return S.cell(a)
def theory_job(a):
    import theory_check as T
    return T.job(a)
if __name__ == "__main__":
    with Pool(F.NPROC) as p:
        tr = np.vstack(p.map(caltraj, m.make_seed_sequence(910_000, F.R_CAL), chunksize=20))
        thr = F.calibrate_thr(tr, cal["target"], F.H_CAL)
        print(f"threshold of CAM: recomputed {thr:.6f}, stored {cal['thr']['CAM-4']:.6f}, equal: {abs(thr - cal['thr']['CAM-4']) < 1e-9}")
        ref = pd.read_csv("results_full/delays_all.csv")
        jobs = [("Normal", "shift +0.5sd", "CAM-4", cal["thr"]["CAM-4"]), ("Gumbel(max)", "outliers 20% x3", "CAM-4", cal["thr"]["CAM-4"]),
                ("Exponential", "scale x0.6", "B&R mixture", cal["thr"]["B&R mixture"]), ("Gamma(k=2)", "shift +1sd", "OKC", cal["thr_okc"]["Gamma(k=2)"])]
        for d, k, nm, taus in p.map(F._cell_job, jobs):
            new = m._cond_delay(taus, F.NU, F.H_DEL)["trunc_delay"]
            old = ref[(ref.distribution == d) & (ref.change == k) & (ref.method == nm)].trunc_delay.iloc[0]
            print(f"main study  {d:12s} {k:16s} {nm:12s} recomputed {new:9.4f} stored {old:9.4f} equal: {abs(new - old) < 1e-9}")
        ref = pd.read_csv("results_extended/ext_n800.csv")
        for rows in p.map(ext_job, [("Normal", "shape Uniform"), ("Exponential", "loc+scale down"), ("Gumbel(max)", "shift +0.25sd")]):
            for r in rows:
                old = ref[(ref.distribution == r["distribution"]) & (ref.change == r["change"]) & (ref.method == r["method"])].trunc_delay.iloc[0]
                print(f"extended    {r['distribution']:12s} {r['change']:16s} {r['method']:12s} recomputed {r['trunc_delay']:9.4f} stored {old:9.4f} equal: {abs(r['trunc_delay'] - old) < 1e-9}")
        if os.path.exists(os.environ.get("SDD_DATA", "Sensorless_drive_diagnosis.txt")):
            C = json.load(open("results_sensor/combos.json"))["combos"][:2]
            TO = json.load(open("results_sensor/n800/okc_thr.json")); ref = pd.read_csv("results_sensor/n800/delays.csv")
            for rows in p.map(sensor_job, [(j, a, b, ks, TO[f"{j}_{a}"]) for j, a, b, ks in C]):
                for r in rows:
                    old = ref[(ref["var"] == r["var"]) & (ref.a == r["a"]) & (ref.b == r["b"]) & (ref.method == r["method"])].trunc_delay.iloc[0]
                    print(f"sensor      ({r['var']},{r['a']},{r['b']}) {r['method']:12s} recomputed {r['trunc_delay']:9.4f} stored {old:9.4f} equal: {abs(r['trunc_delay'] - old) < 1e-9}")
        ref = pd.read_csv("results_theory/oracle_delays.csv")
        rows = sum(p.map(theory_job, [(d, k, 50) for d in F.DISTS for k in ["shift +0.5sd", "outliers 20% x3"]]), [])
        new = pd.DataFrame(rows, columns=["dist", "change", "gamma", "rep", "tau"])
        mg = new.merge(ref, on=["dist", "change", "gamma", "rep"], suffixes=("_n", "_o"))
        eq = ((mg.tau_n == mg.tau_o) | (np.isinf(mg.tau_n) & np.isinf(mg.tau_o))).all()
        print(f"oracle check: {len(mg)} crossing times compared, equal: {bool(eq)}")
