"""CPM-Lepage and CPM-CvM with splits over the whole sequence (pre-split size >= 2, post-split size >= 2),
as in the R package cpm, instead of splits after the reference sample only."""
import numpy as np
from cpm_cvm import CPMCvM


class LepageAll:
    def __init__(self, x_ref, kmin=2, min_post=2):
        x = np.asarray(x_ref, float)
        self.kmin, self.min_post = kmin, min_post
        self.r = np.argsort(np.argsort(x)).astype(float) + 1.0
        self.sorted = np.sort(x)

    def step(self, xnew):
        pos = int(np.searchsorted(self.sorted, xnew))
        self.r[self.r > pos] += 1.0
        self.r = np.append(self.r, pos + 1.0)
        self.sorted = np.insert(self.sorted, pos, xnew)
        N = len(self.r)
        mpost = np.arange(N - self.kmin, self.min_post - 1, -1)
        a = self.r[self.kmin:]
        c = (N + 1) / 2.0
        S1 = np.cumsum(a[::-1])[::-1][: len(mpost)]
        S2 = np.cumsum(((a - c) ** 2)[::-1])[::-1][: len(mpost)]
        k = N - mpost
        mw = (S1 - mpost * c) / np.sqrt(k * mpost * (N + 1) / 12.0)
        mood = (S2 - mpost * (N * N - 1) / 12.0) / np.sqrt(k * mpost * (N + 1) * (N * N - 4) / 180.0)
        return float(np.max(mw * mw + mood * mood))


class CvMAll(CPMCvM):
    """Same exact O(N) update, with split arrays starting at k = 2."""
    def __init__(self, x_ref, min_post=2):
        x = np.asarray(x_ref, float)
        n0 = len(x)
        self.min_post = min_post
        self.R = (np.argsort(np.argsort(x)) + 1).astype(np.int64)
        self.sorted = np.sort(x)
        # A_k, B_k for k = 2..n0 from the reference itself: C_k(z_j) = #{first k obs with rank <= j}
        ind = np.zeros((n0, n0)); ind[np.arange(n0), self.R - 1] = 1.0
        C = np.cumsum(np.cumsum(ind, axis=0), axis=1)          # C[k-1, j-1]
        jj = np.arange(1, n0 + 1, dtype=float)
        A = (C ** 2).sum(axis=1); B = (C * jj).sum(axis=1)
        self.k0 = 2
        self.A, self.B = A[1:].copy(), B[1:].copy()               # k = 2..n0
        self.n0 = self.k0                                         # first split index used by the parent update

