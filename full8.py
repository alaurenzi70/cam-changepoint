"""Additional scenarios (n = 800, nu = 100, horizon 800, 1,000 runs, common target and thresholds of the main study).
  - heavy tails: Student t_3 and lognormal(0,1) in-control laws, with the six changes of the main study;
  - one-sided contamination: 5% of observations replaced by mu + 3|X - mu| (normal, t_3, lognormal);
  - gradual drift: mean increasing by 0.01 sd per observation after the change (normal, lognormal);
  - zero-inflated negative binomial counts (P(0 extra) = 0.3, mean 3, size 2) with count-specific changes;
  - AR(1) in-control data (phi = 0.2, 0.4; normal marginal): realised in-control ARL at the calibrated thresholds.
Distribution-free detectors use the thresholds calibrated on normal data; OKC is recalibrated for each in-control law.
The change-point models receive the data with a jitter of 1e-9 x Uniform(0,1) to break ties at random (counts).
   python full8.py calibrate | evaluate | ar1 | collect"""
import json, os, sys, time, zlib
os.environ.setdefault("CAM_NBURN", "800")
from multiprocessing import Pool
import numpy as np, pandas as pd
import cam_grid6 as m
import full as F
from cpm_cvm import CPMCvM
from pilot2 import OKCStable

OUT = "results_extra"
os.makedirs(f"{OUT}/cells", exist_ok=True)
LN_MU, LN_SD = float(np.exp(0.5)), float(np.sqrt((np.e - 1) * np.e))


def zinb(r, s, pi0=0.3, mean=3.0, size=2.0):
    x = r.negative_binomial(size, size / (size + mean), s).astype(float)
    return np.where(r.random(s) < pi0, 0.0, x)


ZINB_MU = 0.7 * 3.0
ZINB_SD = float(np.sqrt(0.7 * (3.0 + 9.0 / 2.0 + 9.0) - ZINB_MU ** 2))
DISTS = {"t3": (lambda r, s: r.standard_t(3, s), 0.0, float(np.sqrt(3.0))),
         "Lognormal": (lambda r, s: r.lognormal(0.0, 1.0, s), LN_MU, LN_SD),
         "Normal": (lambda r, s: r.normal(size=s), 0.0, 1.0),
         "ZINB": (zinb, ZINB_MU, ZINB_SD)}
STD = ["shift +0.5sd", "shift +1sd", "shift +2sd", "scale x1.5", "scale x0.6", "outliers 20% x3"]
CASES = ([("t3", k) for k in STD] + [("Lognormal", k) for k in STD]
         + [(d, "upper outliers 5% x3") for d in ("Normal", "t3", "Lognormal")]
         + [(d, "drift 0.01sd") for d in ("Normal", "Lognormal")]
         + [("ZINB", k) for k in ("mean x1.5", "zeros 0.3->0.5", "overdispersion size 2->0.7", "outliers 20% mean x3")])


def post_sample(dist, kind, r, n, nu_idx):
    smp, mu, sd = DISTS[dist]
    if dist == "ZINB":
        if kind == "mean x1.5":
            return zinb(r, n, mean=4.5)
        if kind == "zeros 0.3->0.5":
            return zinb(r, n, pi0=0.5)
        if kind == "overdispersion size 2->0.7":
            return zinb(r, n, size=0.7)
        if kind == "outliers 20% mean x3":
            return np.where(r.random(n) < 0.2, zinb(r, n, mean=9.0), zinb(r, n))
    x = smp(r, n)
    if kind == "upper outliers 5% x3":
        return np.where(r.random(n) < 0.05, mu + 3.0 * np.abs(x - mu), x)
    if kind == "drift 0.01sd":
        return x + 0.01 * sd * np.arange(1, n + 1)
    return F.apply_change(kind, r, x, mu, sd)


def simulate(dist, kind, horizon, seed, nu=None, phi=None):
    smp, mu, sd = DISTS[dist]
    r = np.random.default_rng(seed)
    if phi is not None:                       # AR(1) with N(0,1) marginal, burn-in and monitoring contiguous
        e = r.normal(size=F.N_BURN + horizon + 200) * np.sqrt(1 - phi ** 2)
        z = np.empty_like(e); z[0] = r.normal()
        for i in range(1, len(e)):
            z[i] = phi * z[i - 1] + e[i]
        z = z[200:]
        xb, xm = z[:F.N_BURN], z[F.N_BURN:]
    else:
        xb = smp(r, F.N_BURN)
        n_pre = horizon if nu is None else min(nu - 1, horizon)
        x0 = smp(r, n_pre)
        x1 = post_sample(dist, kind, r, horizon - n_pre, n_pre) if kind is not None else smp(r, horizon - n_pre)
        xm = np.concatenate([x0, x1])
    ps = m.online_conformal_pvalues(xb, xm, r)
    jit = 1e-9 * r.random(len(xb) + len(xm))
    return ps, xb, xm, xb + jit[:len(xb)], xm + jit[len(xb):]


cal = json.load(open("results_full/calibration.json"))
THR = dict(cal["thr"])
THR["cpm-CvM"] = json.load(open("results_cvm/800/calibration.json"))["threshold"]
METH = {"CAM-4": ("p", lambda xb, s: F.METHODS["CAM-4"][1](xb, s)),
        "CAM": ("p", lambda xb, s: F.METHODS["CAM"][1](xb, s)),
        "B&R mixture": ("p", lambda xb, s: F.BRTwoSided()),
        "cpm-Lepage": ("j", lambda xb, s: F.CPMLepage(xb)),
        "cpm-CvM": ("j", lambda xb, s: CPMCvM(xb)),
        "OKC": ("x", lambda xb, s: OKCStable(xb, B_max=50, n_blk=15, seed=s))}


def _sig(kind, path):
    ps, xb, xm, xbj, xmj = path
    return {"p": (xb, ps), "x": (xb, xm), "j": (xbj, xmj)}[kind]


def _okc_cal(job):
    dist, seed = job
    path = simulate(dist, None, F.H_CAL, seed)
    xb, sig = _sig("x", path)
    return dist, m.compute_detector_trajectory(OKCStable(xb, B_max=50, n_blk=15, seed=seed), sig)


def stage_calibrate():
    fc = f"{OUT}/okc_calibration.json"
    done = json.load(open(fc)) if os.path.exists(fc) else {}
    with Pool(F.NPROC) as pool:
        for d in ("t3", "Lognormal", "ZINB"):
            if d in done:
                continue
            res = pool.map(_okc_cal, [(d, s) for s in m.make_seed_sequence(925_000 + zlib.crc32(d.encode()) % 1000, F.R_CAL)], chunksize=10)
            tr = np.vstack([t for _, t in res])
            done[d] = F.calibrate_thr(tr, cal["target"], F.H_CAL)
            json.dump(done, open(fc, "w"), indent=1)
            print("OKC", d, done[d], flush=True)
    done["Normal"] = cal["thr_okc"]["Normal"]
    json.dump(done, open(fc, "w"), indent=1)


def _cell(job):
    dist, kind = job
    okc = json.load(open(f"{OUT}/okc_calibration.json"))
    seeds = m.make_seed_sequence(130_000 + zlib.crc32(f"{dist}|{kind}".encode()) % 100_000, F.R_DEL)
    taus = {k: [] for k in METH}
    for s in seeds:
        path = simulate(dist, kind, F.H_DEL, s, nu=F.NU)
        for nm, (kd, fac) in METH.items():
            xb, sig = _sig(kd, path)
            thr = okc[dist] if nm == "OKC" else THR[nm]
            taus[nm].append(m.alarm_time_from_signal(fac(xb, s), sig, thr))
    return dist, kind, [dict(distribution=dist, change=kind, method=nm, **m._cond_delay(np.array(t), F.NU, F.H_DEL))
                        for nm, t in taus.items()]


def stage_evaluate():
    t0 = time.time()
    jobs = [c for c in CASES if not os.path.exists(f"{OUT}/cells/{c[0]}|{c[1]}.csv".replace(" ", "_").replace(">", ""))]
    with Pool(F.NPROC) as pool:
        for dist, kind, rows in pool.imap_unordered(_cell, jobs):
            pd.DataFrame(rows).to_csv(f"{OUT}/cells/{dist}|{kind}.csv".replace(" ", "_").replace(">", ""), index=False)
            print(dist, kind, {r["method"]: round(r["trunc_delay"], 1) for r in rows}, f"[{time.time()-t0:.0f}s]", flush=True)


def _ar1(job):
    phi, nm, seed = job
    path = simulate("Normal", None, F.H_CAL, seed, phi=phi)
    kd, fac = METH[nm]
    xb, sig = _sig(kd, path)
    thr = json.load(open(f"{OUT}/okc_calibration.json"))["Normal"] if nm == "OKC" else THR[nm]
    t = m.alarm_time_from_signal(fac(xb, seed), sig, thr)
    return phi, nm, t


def stage_ar1():
    rows = []
    jobs = [(phi, nm, s) for phi in (0.0, 0.2, 0.4) for nm in METH
            for s in m.make_seed_sequence(140_000 + int(phi * 10), 1000)]
    with Pool(F.NPROC) as pool:
        res = pool.map(_ar1, jobs, chunksize=10)
    df = pd.DataFrame(res, columns=["phi", "method", "tau"])
    df["tau_c"] = np.minimum(df.tau.fillna(np.inf), F.H_CAL)
    out = df.groupby(["phi", "method"]).agg(trunc_ARL=("tau_c", "mean"), P_by_500=("tau", lambda x: np.mean(x <= 500))).reset_index()
    out["ratio_to_target"] = out.trunc_ARL / cal["target"]
    out.to_csv(f"{OUT}/ar1.csv", index=False)
    print(out.to_string(index=False))


def stage_collect():
    pd.concat([pd.read_csv(f"{OUT}/cells/{f}") for f in os.listdir(f"{OUT}/cells")]).to_csv(f"{OUT}/delays_all.csv", index=False)


if __name__ == "__main__":
    {"calibrate": stage_calibrate, "evaluate": stage_evaluate, "ar1": stage_ar1, "collect": stage_collect}[sys.argv[1]]()
