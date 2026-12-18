"""Constants of Section 4 computed with oracle p-values V = 1 - F0(X):
 (1) Table 1: KL(h||U) and the log-growth D_h of the four initial bets for F0 = N(0,1) (quadrature);
 (2) Section 4.5: D_* of the limit bet for changes of shape to Laplace and uniform laws (quadrature), I/D_* for N(0,0.6^2);
 (3) Section 4.5: ratio D_* / max_sigma D_h(f_init^sigma) in the 24 main scenarios (Monte Carlo, 2e6 draws, seed 1).
The limit bet is the clipped method-of-moments Beta fit at the moments of h, capped at 1e6 and shrunk with lambda = 0.05."""
import numpy as np
from scipy import stats, integrate
from scipy.special import betaln
EPS, LAM, CAP, CLIP = 0.5, 0.05, 1e6, (0.05, 50.0)
def bets(v):
    fd, fu = EPS * v ** (EPS - 1), EPS * (1 - v) ** (EPS - 1)
    return {"down": fd, "up": fu, "cup": 0.5 * fd + 0.5 * fu, "cap": 6 * v * (1 - v)}
def mom_fit(m, var):
    k = m * (1 - m) / var - 1; return np.clip(m * k, *CLIP), np.clip((1 - m) * k, *CLIP)
def log_phi(v, a, b):
    lb = (a - 1) * np.log(v) + (b - 1) * np.log1p(-v) - betaln(a, b)
    return np.log((1 - LAM) * np.minimum(np.exp(np.minimum(lb, 50)), CAP) + LAM)
def quad(f, F1):
    """Integral of f against F1, split at quantiles of F1 for accuracy in the tails."""
    qs = F1.ppf(np.r_[1e-14, np.linspace(0.001, 0.999, 41), 1 - 1e-14])
    return sum(integrate.quad(lambda x: F1.pdf(x) * f(x), qs[i], qs[i + 1], limit=200, epsabs=1e-13, epsrel=1e-11)[0]
               for i in range(len(qs) - 1))
N0 = stats.norm()
V = lambda x: np.exp(N0.logsf(x))
def log_bets(x):  # log of the initial bets at v = 1 - Phi(x), from log-tail probabilities (no clipping)
    lv, l1v = N0.logsf(x), N0.logcdf(x)
    ld, lu = np.log(EPS) + (EPS - 1) * lv, np.log(EPS) + (EPS - 1) * l1v
    return {"down": ld, "up": lu, "cup": np.logaddexp(ld, lu) + np.log(0.5), "cap": np.log(6) + lv + l1v}
class Mix:  # 0.8 N(0,1) + 0.2 N(0,9)
    _x = np.linspace(-40, 40, 400001)
    def pdf(self, x): return 0.8 * N0.pdf(x) + 0.2 * stats.norm(0, 3).pdf(x)
    def cdf(self, x): return 0.8 * N0.cdf(x) + 0.2 * stats.norm(0, 3).cdf(x)
    def ppf(self, q): return np.interp(q, self.cdf(self._x), self._x)
def oracle(F1, kl=True):
    out = {"KL": quad(lambda x: np.log(F1.pdf(x)) - N0.logpdf(x), F1) if kl else np.nan}
    for s in ["down", "up", "cup", "cap"]: out[s] = quad(lambda x, s=s: log_bets(x)[s], F1)
    m = quad(V, F1); var = quad(lambda x: V(x) ** 2, F1) - m * m; a, b = mom_fit(m, var)
    out["D*"] = quad(lambda x: log_phi(np.clip(V(x), 1e-300, 1 - 1e-16), a, b), F1); return out
print("(1) Table 1, F0 = N(0,1)")
for name, F1 in [("N(0.5,1)", stats.norm(0.5, 1)), ("N(1,1)", stats.norm(1, 1)), ("N(0,1.5^2)", stats.norm(0, 1.5)),
                 ("N(0,0.6^2)", stats.norm(0, 0.6)), ("0.8N(0,1)+0.2N(0,3^2)", Mix())]:
    o = oracle(F1); print(f"  {name:24s} KL {o['KL']:.3f}  down {o['down']:+.3f}  up {o['up']:+.3f}  cup {o['cup']:+.3f}  cap {o['cap']:+.3f}  D* {o['D*']:.3f}  I/D* {o['KL']/o['D*']:.2f}")
print("(2) changes of shape with the in-control mean and variance, F0 = N(0,1)")
for name, F1 in [("Laplace", stats.laplace(0, 1 / np.sqrt(2))), ("uniform", stats.uniform(-np.sqrt(3), 2 * np.sqrt(3)))]:
    print(f"  {name:8s} D* = {oracle(F1, kl=False)['D*']:+.4f}")
print("(3) D* / best initial bet, 24 main scenarios (oracle p-values, Monte Carlo)")
rng = np.random.default_rng(1); NMC = 2_000_000
DISTS = {"Normal": stats.norm(), "Gamma(2)": stats.gamma(2), "Exponential": stats.expon(), "Gumbel": stats.gumbel_r()}
for dn, F in DISTS.items():
    mu, sd = F.mean(), F.std()
    for k in ["shift +0.5sd", "shift +1sd", "shift +2sd", "scale x1.5", "scale x0.6", "outliers 20% x3"]:
        x = F.rvs(size=NMC, random_state=rng)
        if k.startswith("shift"): x = x + float(k.split("+")[1][:-2]) * sd
        elif k == "scale x1.5": x = mu + 1.5 * (x - mu)
        elif k == "scale x0.6": x = mu + 0.6 * (x - mu)
        else: x = np.where(rng.random(NMC) < 0.2, mu + 3 * (x - mu), x)
        v = np.clip(F.sf(x), 1e-300, 1 - 1e-16)
        d = {s: np.mean(np.log(np.maximum(f, 1e-300))) for s, f in bets(v).items()}; best = max(d, key=d.get)
        a, b = mom_fit(v.mean(), v.var()); Ds = np.mean(log_phi(v, a, b))
        print(f"  {dn:12s} {k:16s} D* {Ds:7.4f}  best initial bet {best:4s} {d[best]:7.4f}  ratio {Ds / d[best]:6.2f}")
