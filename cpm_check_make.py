import sys, numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cpm_cvm import CPMCvM
import os; os.environ["CAM_NBURN"]="800"
from full import CPMLepage
rng = np.random.default_rng(11)
rows, seqs = [], []
for s in range(20):
    n0 = int(rng.integers(30, 120)); T = 80
    xb = rng.normal(size=n0)
    xm = np.concatenate([rng.normal(size=30), rng.standard_t(3, size=T - 30) * (1 + s % 3) + (s % 2)])
    dc, dl = CPMCvM(xb), CPMLepage(xb)
    for t, x in enumerate(xm, 1):
        vc, vl = dc.step(x), dl.step(x)
        if t % 7 == 0:
            rows.append(dict(seq=s, n0=n0, t=t, py_cvm=vc, py_lep=vl))
    seqs.append(pd.DataFrame(dict(seq=s, x=np.concatenate([xb, xm]))))
pd.DataFrame(rows).to_csv("py.csv", index=False); pd.concat(seqs).to_csv("seqs.csv", index=False)
