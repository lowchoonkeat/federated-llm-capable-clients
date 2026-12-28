"""Independent recomputation of the D1 confirmation from preds (no import of confirm_d1*.py)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import re, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score
from src import data as D
R = pathlib.Path("results_d1_confirm"); d = pd.read_csv(R/"runs.csv"); rows = []
Y = {s: np.asarray(D.load("d1", s)[1]._Oracle__y_test) for s in range(10, 20)}
for p in (R/"preds").glob("*.npz"):
    m, _, s = re.match(r"confirm_(.+)_([0-9a-f]{8})_(\d+)$", p.stem).groups(); s = int(s); q = np.load(p)
    y = Y[s]; rows.append((m, s, f1_score(y, q["pred"], labels=np.unique(y), average="macro", zero_division=0), (y == q["pred"]).mean()))
v = pd.DataFrame(rows, columns=["method", "seed", "f1", "acc"])
c = v.merge(d[["method", "seed", "macro_f1"]], on=["method", "seed"]); print(len(v), len(c), "max diff", (c.f1-c.macro_f1).abs().max())
j = v.pivot(index="seed", columns="method", values="f1"); print(j.T.assign(mean=j.mean()).sort_values("mean", ascending=False).round(3).to_string())
print("acc", v.pivot(index="seed", columns="method", values="acc").T.round(2).to_string())
g = np.random.default_rng(7); ps = {}
for m in j.columns.drop("AB2"):
    x = (j.AB2-j[m]).values; b = x[g.integers(0, 10, (20000, 10))].mean(1); ps[m] = wilcoxon(x).pvalue
    print(f"AB2-{m:14s}{x.mean():+.4f} [{np.quantile(b,.025):+.4f},{np.quantile(b,.975):+.4f}] {(x>0).sum()}/10 p={ps[m]:.4f}")
o = sorted(["A2","B2","AB2-noA","AB2-noB"], key=ps.get); h = 0
for i, m in enumerate(o): h = max(h, min(1, ps[m]*(4-i))); print("holm", m, round(h, 4))
frozen = json.load(open("results_v3/selected.json"))["judge"]
print("configs frozen:", all(json.loads(r.config) == frozen[r.method] for r in d.itertuples() if r.method in frozen))
print(d.groupby("method")[["gmm_clean_frac","gmm_acc_clean","gmm_acc_noisy","n_pred_classes"]].mean().round(2).to_string())
for s in (10, 13): print("test class share (top5)", s, np.round(np.sort(np.bincount(Y[s])/len(Y[s]))[::-1][:5], 2))
