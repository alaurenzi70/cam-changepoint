"""Pilot, second pass: (a) OKC with stable variance normalisation; (b) CAM variants whose
initial betting stage also covers non-monotone p-value shapes. Same seeds/target ARL as pilot.py."""
import sys, time, zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd
import cam_grid6 as m
import pilot as P


class OKCStable(P.OnlineKernelCUSUM):
    """Same statistic; Eh^2 and Cov(h) estimated from 20,000 random quadruples resampled
    from the reference sample (the 4/6-way split of M=200 points gives negative variances)."""

    def __init__(self, x_ref, B_max=20, n_blk=8, n_mc=20_000, seed=0):
        super().__init__(x_ref, B_max, n_blk)
        x_ref = np.asarray(x_ref, float)
        r = np.random.default_rng(seed)
        idx = r.integers(0, len(x_ref), (2 * n_mc, 6))
        srt = np.sort(idx, axis=1)
        idx = idx[(np.diff(srt, axis=1) > 0).all(axis=1)][:n_mc]
        a, ap, y, yp, app, appp = (x_ref[idx[:, i]] for i in range(6))
        k = lambda u, v: np.exp(-self.c * (u - v) ** 2)
        h1 = k(a, ap) + k(y, yp) - k(a, yp) - k(ap, y)
        h2 = k(app, appp) + k(y, yp) - k(app, yp) - k(appp, y)
        Eh_sq = np.mean(h1 ** 2)
        Covh = np.mean(h1 * h2) - h1.mean() * h2.mean()
        var = (Eh_sq / n_blk + (1 - 1 / n_blk) * Covh) / (self.omega * (self.omega - 1) / 2)
        self.sd = np.sqrt(var)


def _u(p, e=0.5):
    return 0.5 * e * p ** (e - 1.0) + 0.5 * e * (1.0 - p) ** (e - 1.0)


class CAMU(m.CAMCUSUM):          # initial bet: U-shaped (both tails)
    def _finit(self, p):
        return _u(p, self.eps)


class CAMCenter(m.CAMCUSUM):     # initial bet: inverted U, Beta(2,2)
    def _finit(self, p):
        return 6.0 * p * (1.0 - p)


class CAMMulti:
    """Average of CAM components with different initial bets (an e-detector mixture)."""

    def __init__(self, gamma, comps):
        self.c = [C(gamma) for C in comps]

    def step(self, p):
        return float(np.mean([c.step(p) for c in self.c]))


NEW = {
    "CAM-3 (+U)": lambda: CAMMulti(P.GAMMA, [m.CAMCUSUM, m.CAMLargePCUSUM, CAMU]),
    "CAM-4 (+U,+centre)": lambda: CAMMulti(P.GAMMA, [m.CAMCUSUM, m.CAMLargePCUSUM, CAMU, CAMCenter]),
}


def _cal_conf(name):
    seeds = m.make_seed_sequence(777_000, P.R_CAL)
    ps = [P.simulate("Normal", None, P.N_BURN, P.H_CAL, None, s)[0] for s in seeds]
    return name, P.trajectories(NEW[name], ps)


def _cal_okc(dist):
    seeds = m.make_seed_sequence(888_000 + zlib.crc32(dist.encode()) % 1000, P.R_CAL)
    trs = []
    for s in seeds:
        _, xb, xm = P.simulate(dist, None, P.N_BURN, P.H_CAL, None, s)
        trs.append(m.compute_detector_trajectory(OKCStable(xb, seed=s), xm))
    return dist, np.vstack(trs)


def _eval(args):
    dist, kind, thr, thr_okc = args
    seeds = m.make_seed_sequence(50_000 + zlib.crc32(f"{dist}|{kind}".encode()) % 100_000, P.R_DEL)
    paths = [(s, *P.simulate(dist, kind, P.N_BURN, P.H_DEL, P.NU, s)) for s in seeds]
    rows = []
    for name, mk in NEW.items():
        taus = np.array([m.alarm_time_from_signal(mk(), ps, thr[name]) for _, ps, _, _ in paths])
        rows.append(dict(distribution=dist, change=kind, method=name, **m._cond_delay(taus, P.NU, P.H_DEL)))
    taus = np.array([m.alarm_time_from_signal(OKCStable(xb, seed=s), xm, thr_okc) for s, _, xb, xm in paths])
    rows.append(dict(distribution=dist, change=kind, method="OKC (Wei-Xie)", **m._cond_delay(taus, P.NU, P.H_DEL)))
    return rows


if __name__ == "__main__":
    target = float(pd.read_csv("pilot_calibration.csv").query("method=='CAM'")["realised_ARL"].iloc[0])
    t0 = time.time()
    with Pool(2) as pool:
        cal = dict(pool.map(_cal_conf, list(NEW)))
        thr = {n: P.calibrate(tr, target, P.H_CAL) for n, tr in cal.items()}
        okc = dict(pool.map(_cal_okc, list(P.DISTS)))
        thr_okc = {d: P.calibrate(tr, target, P.H_CAL) for d, tr in okc.items()}
        chk = [dict(method=n, threshold=thr[n], realised_ARL=m._arl_cens_from_trajs(cal[n], thr[n], P.H_CAL)[0]) for n in cal] + \
              [dict(method=f"OKC {d}", threshold=thr_okc[d], realised_ARL=m._arl_cens_from_trajs(okc[d], thr_okc[d], P.H_CAL)[0]) for d in okc]
        print(pd.DataFrame(chk).to_string(index=False), f"[{time.time()-t0:.0f}s]", flush=True)
        pd.DataFrame(chk).to_csv("pilot2_calibration.csv", index=False)
        rows = sum(pool.map(_eval, [(d, k, thr, thr_okc[d]) for d in P.DISTS for k in P.CHANGES]), [])
    pd.DataFrame(rows).to_csv("pilot2_delays.csv", index=False)
    print(f"done {time.time()-t0:.0f}s")
