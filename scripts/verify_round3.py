"""Independent recomputation of round 3 from preds. Usage: verify_round3.py dev|judge"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import re, hashlib, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score
from src import data as D
R = pathlib.Path("results_v4"); mode = sys.argv[1]
d = pd.read_csv(R/("dev_runs.csv" if mode == "dev" else "judge_runs.csv")); ds = lambda s: "lt_dev" if s < 110 else "lt_j1" if s < 125 else "lt_j2"
Y = {s: np.asarray(D.load(ds(s), s)[1]._Oracle__y_test) for s in sorted(set(d.seed))}
d["h"] = [hashlib.sha256(c.encode()).hexdigest()[:8] for c in d.config]; f = []
for r in d.itertuples():
    p = [x for x in (R/("preds" if mode == "dev" else "preds_judge")).glob(f"*_{r.method}_{r.h}_{r.seed}.npz")]; assert len(p) == 1, (r.method, r.seed, p)
    q = np.load(p[0]); y = Y[r.seed]; f.append(f1_score(y, q["pred"], labels=np.unique(y), average="macro", zero_division=0))
d["f"] = f; print(len(d), "dup", d.duplicated(["method","seed","h"]).sum(), "max diff", (d.f-d.macro_f1).abs().max())
j = d.pivot(index="seed", columns=["method","h"] if mode == "dev" else "method", values="f"); print(j.T.assign(mean=j.mean()).round(4).to_string())
if mode == "judge":
    g = np.random.default_rng(7); ps = {}; keep = ["A3","B3","AB3-noA","AB3-noB","LLM-note"]
    for m in j.columns.drop("AB3"):
        x = (j.AB3-j[m]).values; b = x[g.integers(0, 10, (20000, 10))].mean(1); ps[m] = wilcoxon(x).pvalue
        print(f"AB3-{m:12s}{x.mean():+.4f} [{np.quantile(b,.025):+.4f},{np.quantile(b,.975):+.4f}] {(x>0).sum()}/10 j1 {x[:5].mean():+.4f} j2 {x[5:].mean():+.4f} p={ps[m]:.4f}")
    h = 0
    for i, m in enumerate(sorted(keep, key=ps.get)): h = max(h, min(1, ps[m]*(5-i))); print("holm", m, round(h, 4))
