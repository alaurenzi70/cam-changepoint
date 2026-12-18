"""Change-point model with the two-sample Cramer-von Mises statistic (Ross & Adams 2012, JQT;
R package cpm). At time t the sequence (reference + monitoring, N obs) is split at every k >= n
(the reference is known to be in control) with at least `min_post` observations after the split;
for each split the Anderson (1962) statistic T_k is standardised by its exact permutation mean
and variance, and the detector is max_k (T_k - E T_k) / sd(T_k). Distribution-free (ranks only).

Exact O(N) update per observation: with C_k(z) = #{first k obs <= z} and C_N the pooled count,
sum_z (F_pre - F_post)^2 = a^2 A_k - 2ab B_k + b^2 S2, with A_k = sum_z C_k(z)^2,
B_k = sum_z C_k(z) C_N(z), S2 = sum_j j^2, a = 1/k + 1/(N-k), b = 1/(N-k)."""
import numpy as np


class CPMCvM:
    def __init__(self, x_ref, min_post=2):
        x = np.asarray(x_ref, float)
        self.n0 = len(x)
        self.min_post = min_post
        self.R = (np.argsort(np.argsort(x)) + 1).astype(np.int64)   # ranks in time order
        self.sorted = np.sort(x)
        N = self.n0
        s = N * (N + 1) * (2 * N + 1) / 6.0
        self.A = np.array([s])          # splits k = n0 .. N
        self.B = np.array([s])

    def step(self, xnew):
        No = len(self.R)
        r = int(np.searchsorted(self.sorted, xnew))       # old obs below xnew
        R = self.R
        le = R <= r
        w = np.where(le, No - r, No - R + 1).astype(float)
        cle = np.cumsum(le)[self.n0 - 1:]                  # c_k for k = n0..No
        cw = np.cumsum(w)[self.n0 - 1:]
        self.A = self.A + cle.astype(float) ** 2
        self.B = self.B + cw + cle * (r + 1.0)
        N = No + 1
        s = N * (N + 1) * (2 * N + 1) / 6.0
        self.A = np.append(self.A, s)
        self.B = np.append(self.B, s)
        R[R > r] += 1
        self.R = np.append(R, r + 1)
        self.sorted = np.insert(self.sorted, r, xnew)
        kmax = N - self.min_post
        if kmax < self.n0:
            return 0.0
        k = np.arange(self.n0, kmax + 1, dtype=float)
        m2 = N - k
        a = 1.0 / k + 1.0 / m2
        b = 1.0 / m2
        nk = len(k)
        S = a * a * self.A[:nk] - 2 * a * b * self.B[:nk] + b * b * s
        T = k * m2 / N ** 2 * S
        ET = (1.0 + 1.0 / N) / 6.0
        VT = (N + 1.0) / (45.0 * N * N) * (4 * k * m2 * N - 3 * (k * k + m2 * m2) - 2 * k * m2) / (4 * k * m2)
        return float(np.max((T - ET) / np.sqrt(VT)))


if __name__ == "__main__":
    from scipy.stats import cramervonmises_2samp
    rng = np.random.default_rng(1)
    for trial in range(5):
        n0 = int(rng.integers(5, 40))
        xr = rng.normal(size=n0)
        xm = rng.standard_t(3, size=30) + (trial % 2)
        d = CPMCvM(xr)
        allx = list(xr)
        err = 0.0
        for t, x in enumerate(xm):
            v = d.step(x)
            allx.append(x)
            N = len(allx)
            best = -np.inf
            for k in range(n0, N - 1):
                m1, m2 = k, N - k
                T = cramervonmises_2samp(allx[:k], allx[k:], method="asymptotic").statistic
                ET = (1 + 1 / N) / 6
                VT = (N + 1) / (45 * N * N) * (4 * m1 * m2 * N - 3 * (m1 ** 2 + m2 ** 2) - 2 * m1 * m2) / (4 * m1 * m2)
                best = max(best, (T - ET) / np.sqrt(VT))
            if N - 2 >= n0:
                err = max(err, abs(v - best) / max(1, abs(best)))
        print(trial, n0, "max rel err", err)
