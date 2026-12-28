"""Independent recomputation of macro-F1 from saved predictions, plus H1-H3 tests."""
import sys, pathlib, itertools, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import data as D
R = pathlib.Path(__file__).resolve().parents[1] / "results"
runs = pd.read_csv(R / "runs.csv"); f0 = next((R/"preds").glob("*AB.npz"))
z = np.load(f0, allow_pickle=True); print(f0.name, {k: z[k].shape for k in z.files})
def f1(y, p):
    s = []
    for c in np.unique(y):
        tp = ((y==c)&(p==c)).sum(); s.append(2*tp/((y==c).sum()+(p==c).sum()))
    return np.mean(s)
pk = "pred"; T = {}
def truth(ds, seed):
    if (ds, seed) not in T:
        t = D.load_table(ds); y = D.make_split(t, ds, seed)[1]._Oracle__y_test   # read only for auditing
        T[ds, seed] = y
    return T[ds, seed]
bad = 0; worst = 0
for r in runs.itertuples():
    q = np.load(R/"preds"/f"{r.dataset}_{r.llm}_{r.seed}_{r.method}.npz", allow_pickle=True)
    pred = q[pk]; pred = pred.argmax(1) if pred.ndim == 2 else pred
    e = abs(f1(truth(r.dataset, r.seed), pred) - r.macro_f1); worst = max(worst, e); bad += e > 1e-6
print("rows", len(runs), "mismatch", bad, "max err", worst)
def exact(d):  # exact two-sided signed-rank by enumeration
    d = d[d != 0]; r = pd.Series(abs(d)).rank().to_numpy(); w = r[d > 0].sum(); m = r.sum()/2
    a = np.array([np.dot(s, r) for s in itertools.product((0,1), repeat=len(d))]); return np.mean(abs(a-m) >= abs(w-m)-1e-9)
for (ds, l), g in runs.groupby(["dataset", "llm"]):
    t = g.pivot(index="seed", columns="method", values="macro_f1")
    for b in ("A-Fed", "B-Auto", "ZSD-FedAvg", "LLM0"):
        d = (t["AB"]-t[b]).to_numpy(); print(ds, l, "AB -", b, f"{d.mean():+.4f} wins {(d>0).sum()}/10 p={exact(d):.4f}", np.round(d,3))
