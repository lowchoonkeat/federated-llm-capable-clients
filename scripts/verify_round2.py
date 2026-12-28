"""Independent recomputation of round 2 (does not import round2*.py)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import re, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src import data as D
R = pathlib.Path("results_v3"); d = pd.read_csv(R/"dev_runs.csv")
Y = {s: np.asarray(D.load("d2", s)[1]._Oracle__y_test) for s in sorted(set(d.seed))}
rows = []
for p in (R/"preds").glob("*.npz"):
    st, m, _, s = re.match(r"(tune|judge)_(.+)_([0-9a-f]{8})_(\d+)$", p.stem).groups()
    q = np.load(p); s = int(s); assert len(q["pred"]) == len(Y[s])
    assert (q["pred"] == q["probs"].argmax(1)).all()
    rows.append((st, m, s, f1_score(Y[s], q["pred"], average="macro", zero_division=0), (q["pred"] == Y[s]).mean()))
v = pd.DataFrame(rows, columns=["stage","method","seed","f1","acc"])
print("runs", len(d), "preds", len(v), "dup rows", d.duplicated(["stage","method","seed","config"]).sum())
for st in ("tune","judge"):
    for m in v[v.stage==st].method.unique():
        a = np.sort(v[(v.stage==st)&(v.method==m)].f1); b = np.sort(d[(d.stage==st)&(d.method==m)].macro_f1)
        assert len(a)==len(b) and np.abs(a-b).max()<1e-9, (st,m)
print("all F1 match")
j = v[v.stage=="judge"].pivot(index="seed", columns="method", values="f1"); assert j.shape==(10,13) and j.notna().all().all()
print(j.round(3).T.assign(mean=j.mean()).sort_values("mean", ascending=False).round(3).to_string())
acc = v[v.stage=="judge"].groupby("method").acc.mean(); print("acc", acc.round(3).to_dict())
rng = np.random.default_rng(7)
for m in ["A2","B2","AB2-noA","AB2-noB","LLM-note","AB2-nofuse","AB2-labelonly","A-Fed+fuse","LLM0"]:
    x = (j["AB2"]-j[m]).values; bs = x[rng.integers(0,10,(20000,10))].mean(1)
    print(f"AB2-{m:14s} {x.mean():+.4f} CI[{np.quantile(bs,.025):+.4f},{np.quantile(bs,.975):+.4f}] win {(x>0).sum()}/10 min {x.min():+.4f}")
sel = json.load(open(R/"selected.json"))["judge"]
for m,c in sel.items():
    for r in d[(d.stage=="judge")&(d.method==m)].config: assert json.loads(r)==json.loads(json.dumps(c)), m
print("judge configs == frozen")
t = d[d.stage=="tune"].groupby(["method","config"]).macro_f1.mean()
for m in ("AB2","A2","B2"): print(m, "chosen is max:", json.loads(t[m].idxmax())==sel[m], t[m].round(4).tolist())
