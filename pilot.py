"""
Pilot study for the CAM repositioning.

Question: does CAM's nonparametric adaptive betting beat
  (i)  the restarted conformal mixture of Bhattacharyya & Ramdas (2026),
  (ii) the Online Kernel CUSUM of Wei & Xie (2026),
on changes that are NOT level shifts (variance up/down, outlier contamination),
at matched realised in-control ARL?

Builds on cam_grid6 (unchanged): same p-values, CAM implementation, calibration logic.
"""
import math
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

import cam_grid6 as m
from cam_mixture import MixturePowerBilateral

# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------
BR_THETA = np.array([0.15, 0.30, 0.50, 0.75, 1.0])   # grid used by B&R in their ARL experiment


class BRRestartedMixture:
    """Bhattacharyya & Ramdas (2026), ARL version with unit weights:
    Z_t = max_k  mean_theta  prod_{j=k}^t f_theta(p_j),   f_theta(p) = theta p^(theta-1).
    side='small' bets on small p; side='large' uses 1-p."""

    def __init__(self, side="small", theta=BR_THETA, cap=200_000):
        self.side = side
        self.th = np.asarray(theta, float)
        self.logth = np.log(self.th)
        self.L = np.empty((cap, len(self.th)))   # log-products for each restart k
        self.t = 0

    def step(self, p):
        q = p if self.side == "small" else 1.0 - p
        q = min(max(q, 1e-300), 1.0)
        lf = self.logth + (self.th - 1.0) * math.log(q)
        t = self.t
        self.L[:t] += lf
        self.L[t] = lf
        self.t = t + 1
        Lk = self.L[: t + 1]
        mx = Lk.max(axis=1, keepdims=True)
        logmix = mx[:, 0] + np.log(np.exp(Lk - mx).mean(axis=1))
        return float(np.exp(min(logmix.max(), 700.0)))


class BRTwoSided:
    """Two-sided B&R: average of the small-p and large-p e-detectors (same construction as CAM)."""

    def __init__(self, cap=200_000):
        self.s = BRRestartedMixture("small", cap=cap)
        self.l = BRRestartedMixture("large", cap=cap)

    def step(self, p):
        return 0.5 * (self.s.step(p) + self.l.step(p))


class FixedUBet:
    """e-CUSUM with a fixed U-shaped bet 0.5*eps*p^(eps-1) + 0.5*eps*(1-p)^(eps-1)."""

    def __init__(self, eps=0.5):
        self.eps = eps
        self.M = 0.0

    def step(self, p):
        e = self.eps
        f = 0.5 * e * p ** (e - 1.0) + 0.5 * e * (1.0 - p) ** (e - 1.0)
        self.M = f * max(self.M, 1.0)
        return self.M


class OnlineKernelCUSUM:
    """Python port of Wei & Xie (2026), funcs/online_kernel_cusum.m (univariate, Gaussian RBF).
    Statistic: max over block sizes B in omega_B of  mean_blocks MMD^2_B / sqrt(Var_B).
    Uses the in-control reference sample (here: the burn-in)."""

    def __init__(self, x_ref, B_max=20, n_blk=8):
        x_ref = np.asarray(x_ref, float)
        M = len(x_ref)
        assert (n_blk + 1) * B_max - 1 <= M
        self.B_max, self.N = B_max, n_blk
        d = np.abs(x_ref[:, None] - x_ref[None, :])
        self.bw = float(np.median(d[d > 0]))
        self.c = 1.0 / (2.0 * self.bw ** 2)
        k = lambda a, b: np.exp(-self.c * (a - b) ** 2)

        # variance normalisation (Eh_square.m, Covariance_h.m)
        s4 = M // 4
        x, xp, y, yp = (x_ref[i * s4:(i + 1) * s4] for i in range(4))
        Eh_sq = np.mean((k(x, xp) + k(y, yp) - k(x, yp) - k(xp, y)) ** 2)
        s6 = M // 6
        x, xp, y, yp, xpp, xppp = (x_ref[i * s6:(i + 1) * s6] for i in (0, 1, 2, 3, 4, 5))
        K1 = k(x, xp) + k(y, yp) - k(x, yp) - k(xp, y)
        K2 = k(xpp, xppp) + k(y, yp) - k(xpp, yp) - k(xppp, y)
        Covh = np.mean(K1 * K2) - K1.mean() * K2.mean()
        self.omega = np.arange(2, B_max + 1, 2)
        var = (Eh_sq / n_blk + (1 - 1 / n_blk) * Covh) / (self.omega * (self.omega - 1) / 2)
        self.sd = np.sqrt(np.maximum(var, 1e-300))

        # reference blocks: x_ref[M-(N+1)B+1 : M-B+1] (0-based), N blocks of size B_max
        start = M - (n_blk + 1) * B_max + 1
        ref = x_ref[start:start + n_blk * B_max].reshape(n_blk, B_max)
        self.ref = ref
        self.Kyy_mean = np.mean(np.exp(-self.c * (ref[:, :, None] - ref[:, None, :]) ** 2), axis=0)
        # initial post window: last B_max-1 reference points (filled as in the MATLAB code)
        self.win = list(x_ref[M - B_max + 1:])
        w = np.asarray(self.win)
        self.Kxx = np.zeros((B_max, B_max))
        self.Kxy = np.zeros((B_max, B_max))      # mean over blocks of k(x_i, y_{b,j})
        self.Kxx[1:, 1:] = np.exp(-self.c * (w[:, None] - w[None, :]) ** 2)
        self.Kxy[1:, :] = np.exp(-self.c * (w[:, None, None] - ref[None, :, :]) ** 2).mean(axis=1)

    def step(self, xnew):
        B = self.B_max
        self.win.append(float(xnew))
        self.win = self.win[-B:]
        w = np.asarray(self.win)
        self.Kxx[:-1, :-1] = self.Kxx[1:, 1:]
        row = np.exp(-self.c * (xnew - w) ** 2)
        self.Kxx[-1, :] = row
        self.Kxx[:, -1] = row
        self.Kxy[:-1] = self.Kxy[1:]
        self.Kxy[-1] = np.exp(-self.c * (xnew - self.ref) ** 2).mean(axis=0)
        T = self.Kxx + self.Kyy_mean - self.Kxy - self.Kxy.T
        R = T[::-1, ::-1]
        S = np.diagonal(R.cumsum(0).cumsum(1))          # sum of trailing b x b block, b = 1..B
        tr = np.cumsum(np.diagonal(R))
        b = self.omega
        mmd = (S[b - 1] - tr[b - 1]) / (b * (b - 1))
        return float(np.max(mmd / self.sd))


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
DISTS = {
    "Normal": dict(sample=lambda r, s: r.normal(0.0, 1.0, s), mu=0.0, sd=1.0),
    "Gamma(k=2)": dict(sample=lambda r, s: r.gamma(2.0, 1.0, s), mu=2.0, sd=math.sqrt(2.0)),
    "Exponential": dict(sample=lambda r, s: r.exponential(1.0, s), mu=1.0, sd=1.0),
}


def change_fn(kind, mu, sd):
    if kind == "shift +1sd":
        return lambda r, x: x + sd
    if kind == "scale x1.5":
        return lambda r, x: mu + 1.5 * (x - mu)
    if kind == "scale x0.6":
        return lambda r, x: mu + 0.6 * (x - mu)
    if kind == "outliers 20% x3":
        return lambda r, x: np.where(r.random(len(x)) < 0.2, mu + 3.0 * (x - mu), x)
    raise ValueError(kind)


CHANGES = ["shift +1sd", "scale x1.5", "scale x0.6", "outliers 20% x3"]


def simulate(dist, kind, n_burn, horizon, nu, seed):
    """Returns (p-values, burn-in, monitoring stream). Same RNG order as cam_grid6.simulate_paths."""
    spec = DISTS[dist]
    rng = np.random.default_rng(seed)
    x_burn = spec["sample"](rng, n_burn)
    n_pre = horizon if nu is None else min(nu - 1, horizon)
    x0 = spec["sample"](rng, n_pre)
    x1 = spec["sample"](rng, horizon - n_pre)
    if kind is not None and len(x1):
        x1 = change_fn(kind, spec["mu"], spec["sd"])(rng, x1)
    x_mon = np.concatenate([x0, x1])
    ps = m.online_conformal_pvalues(x_burn, x_mon, rng)
    return ps, x_burn, x_mon


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
GAMMA = 200.0
N_BURN = 200
H_CAL, R_CAL = 2500, 800
H_DEL, R_DEL, NU = 800, 400, 100


def conformal_factories():
    return {
        "CAM": lambda: m.CAMTwoSidedDetector(GAMMA),
        "B&R mixture": lambda: BRTwoSided(cap=H_CAL + 5),
        "MixturePower": lambda: MixturePowerBilateral(),
        "Power(fixed)": lambda: m.PowerCUSUMBilateral(0.5),
        "U-bet(fixed)": lambda: FixedUBet(0.5),
    }


def trajectories(make, signals):
    return np.vstack([m.compute_detector_trajectory(make(), s) for s in signals])


def calibrate(trajs, target, horizon):
    lo = float(np.min(trajs)) - 1e-9
    hi = float(np.max(trajs)) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        arl, _ = m._arl_cens_from_trajs(trajs, mid, horizon)
        if arl < target:
            lo = mid
        else:
            hi = mid
    return hi


def _cal_conformal(name):
    seeds = m.make_seed_sequence(777_000, R_CAL)
    ps = [simulate("Normal", None, N_BURN, H_CAL, None, s)[0] for s in seeds]
    tr = trajectories(conformal_factories()[name], ps)
    return name, tr


def _cal_okc(dist):
    seeds = m.make_seed_sequence(888_000 + zlib.crc32(dist.encode()) % 1000, R_CAL)
    trs = []
    for s in seeds:
        _, xb, xm = simulate(dist, None, N_BURN, H_CAL, None, s)
        trs.append(m.compute_detector_trajectory(OnlineKernelCUSUM(xb), xm))
    return dist, np.vstack(trs)


def _eval_cell(args):
    dist, kind, thr_conf, thr_okc = args
    seeds = m.make_seed_sequence(50_000 + zlib.crc32(f"{dist}|{kind}".encode()) % 100_000, R_DEL)
    paths = [simulate(dist, kind, N_BURN, H_DEL, NU, s) for s in seeds]
    rows = []
    for name, make in conformal_factories().items():
        taus = np.array([m.alarm_time_from_signal(make(), ps, thr_conf[name]) for ps, _, _ in paths])
        rows.append(dict(distribution=dist, change=kind, method=name, **m._cond_delay(taus, NU, H_DEL)))
    taus = np.array([m.alarm_time_from_signal(OnlineKernelCUSUM(xb), xm, thr_okc) for _, xb, xm in paths])
    rows.append(dict(distribution=dist, change=kind, method="OKC (Wei-Xie)", **m._cond_delay(taus, NU, H_DEL)))
    return rows


def main(out_prefix="pilot"):
    t0 = time.time()
    with Pool(2) as pool:
        # 1. common target ARL = realised ARL of two-sided CAM at design gamma (as in the paper)
        cal = dict(pool.map(_cal_conformal, list(conformal_factories())))
        target, cens = m._arl_cens_from_trajs(cal["CAM"], GAMMA, H_CAL)
        print(f"target ARL (CAM at gamma={GAMMA:g}): {target:.1f}  censored {cens:.3f}  [{time.time()-t0:.0f}s]", flush=True)
        thr_conf = {"CAM": GAMMA}
        for name, tr in cal.items():
            if name != "CAM":
                thr_conf[name] = calibrate(tr, target, H_CAL)
        okc = dict(pool.map(_cal_okc, list(DISTS)))
        thr_okc = {d: calibrate(tr, target, H_CAL) for d, tr in okc.items()}
        print("thresholds:", {k: round(v, 3) for k, v in thr_conf.items()}, {k: round(v, 3) for k, v in thr_okc.items()},
              f"[{time.time()-t0:.0f}s]", flush=True)
        check = [dict(method=n, realised_ARL=m._arl_cens_from_trajs(cal[n], thr_conf[n], H_CAL)[0]) for n in cal] + \
                [dict(method=f"OKC {d}", realised_ARL=m._arl_cens_from_trajs(okc[d], thr_okc[d], H_CAL)[0]) for d in okc]
        pd.DataFrame(check).to_csv(f"{out_prefix}_calibration.csv", index=False)
        print(pd.DataFrame(check).to_string(index=False), flush=True)

        cells = [(d, k, thr_conf, thr_okc[d]) for d in DISTS for k in CHANGES]
        rows = sum(pool.map(_eval_cell, cells), [])
    df = pd.DataFrame(rows)
    df.attrs["target_arl"] = target
    df.to_csv(f"{out_prefix}_delays.csv", index=False)
    print(f"done in {time.time()-t0:.0f}s")
    return df


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pilot")
