"""Multivariate version of the Python port of Wei & Xie's online_kernel_cusum.m (pilot.OnlineKernelCUSUM),
used only to validate the port against published experiments (d = 20). Identical to the univariate
port when d = 1. Gaussian RBF kernel exp(-||x-y||^2 / (2 r^2)), r = median pairwise distance."""
import numpy as np


def _sq(a, b):
    return ((a[..., None, :] - b[..., None, :, :]) ** 2).sum(-1) if False else None


class OKCMD:
    def __init__(self, x_ref, B_max=50, n_blk=15, med_sub=500, rng=None):
        x_ref = np.asarray(x_ref, float)
        if x_ref.ndim == 1:
            x_ref = x_ref[:, None]
        M = len(x_ref)
        assert (n_blk + 1) * B_max - 1 <= M
        self.B_max, self.N = B_max, n_blk
        sub = x_ref if M <= med_sub else x_ref[:med_sub]
        D = np.sqrt(((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1))
        self.bw = float(np.median(D[np.triu_indices(len(sub), 1)]))
        self.c = 1.0 / (2.0 * self.bw ** 2)
        kp = lambda a, b: np.exp(-self.c * ((a - b) ** 2).sum(-1))          # paired kernel
        s4 = M // 4
        x, xp, y, yp = (x_ref[i * s4:(i + 1) * s4] for i in range(4))
        Eh_sq = np.mean((kp(x, xp) + kp(y, yp) - kp(x, yp) - kp(xp, y)) ** 2)
        s6 = M // 6
        x, xp, y, yp, xpp, xppp = (x_ref[i * s6:(i + 1) * s6] for i in range(6))
        K1 = kp(x, xp) + kp(y, yp) - kp(x, yp) - kp(xp, y)
        K2 = kp(xpp, xppp) + kp(y, yp) - kp(xpp, yp) - kp(xppp, y)
        Covh = np.mean(K1 * K2) - K1.mean() * K2.mean()
        self.omega = np.arange(2, B_max + 1, 2)
        var = (Eh_sq / n_blk + (1 - 1 / n_blk) * Covh) / (self.omega * (self.omega - 1) / 2)
        self.sd = np.sqrt(np.maximum(var, 1e-300))
        start = M - (n_blk + 1) * B_max + 1
        ref = x_ref[start:start + n_blk * B_max].reshape(n_blk, B_max, -1)
        self.ref = ref
        self.Kyy_mean = np.mean(np.exp(-self.c * ((ref[:, :, None, :] - ref[:, None, :, :]) ** 2).sum(-1)), axis=0)
        w = x_ref[M - B_max + 1:]
        self.win = list(w)
        self.Kxx = np.zeros((B_max, B_max))
        self.Kxy = np.zeros((B_max, B_max))
        self.Kxx[1:, 1:] = np.exp(-self.c * ((w[:, None, :] - w[None, :, :]) ** 2).sum(-1))
        self.Kxy[1:, :] = np.exp(-self.c * ((w[:, None, None, :] - ref[None]) ** 2).sum(-1)).mean(axis=1)

    def step(self, xnew):
        xnew = np.atleast_1d(np.asarray(xnew, float))
        B = self.B_max
        self.win.append(xnew)
        self.win = self.win[-B:]
        w = np.asarray(self.win)
        self.Kxx[:-1, :-1] = self.Kxx[1:, 1:]
        row = np.exp(-self.c * ((xnew - w) ** 2).sum(-1))
        self.Kxx[-1, :] = row
        self.Kxx[:, -1] = row
        self.Kxy[:-1] = self.Kxy[1:]
        self.Kxy[-1] = np.exp(-self.c * ((xnew - self.ref) ** 2).sum(-1)).mean(axis=0)
        T = self.Kxx + self.Kyy_mean - self.Kxy - self.Kxy.T
        R = T[::-1, ::-1]
        S = np.diagonal(R.cumsum(0).cumsum(1))
        tr = np.cumsum(np.diagonal(R))
        b = self.omega
        mmd = (S[b - 1] - tr[b - 1]) / (b * (b - 1))
        return float(np.max(mmd / self.sd))


if __name__ == "__main__":
    import time
    from pilot import OnlineKernelCUSUM
    rng = np.random.default_rng(3)
    xr = rng.normal(size=800); xm = rng.normal(size=300) * 1.3
    a, b = OnlineKernelCUSUM(xr, 50, 15), OKCMD(xr, 50, 15, med_sub=10_000)
    print("d=1 max abs diff:", max(abs(a.step(x) - b.step(x)) for x in xm))
    xr = rng.normal(size=(10_000, 20)); t = time.time(); d = OKCMD(xr); print("init", time.time() - t)
    t = time.time()
    for x in rng.normal(size=(1000, 20)): d.step(x)
    print("per step", (time.time() - t) / 1000)
