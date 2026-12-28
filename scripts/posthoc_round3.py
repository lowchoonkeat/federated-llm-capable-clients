"""Post hoc (not part of the round 3 judgement): A3 SLM fused with note-LLM; note effect LLM-note minus LLM0 per dataset."""
import sys, pathlib, json; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src import data as D
R = pathlib.Path("results_v4"); P = R/"preds_judge"
a = json.load(open(R/"judge_config.json"))["configs"]; b = json.load(open(R/"selected.json"))["chosen"]
print("config == selected:", {m: a[m] == b[m] for m in a if m in b}, "not in selected:", [m for m in a if m not in b])
for m in a:
    if m not in b: print(m, "differs from AB3 in", {k: (b["AB3"][k], a[m][k]) for k in a[m] if a[m][k] != b["AB3"][k]})
def L(m, s): q = list(P.glob(f"judge_{m}_????????_{s}.npz")); assert len(q) == 1; return np.load(q[0])
n = lambda p: p/p.sum(1, keepdims=True)
g = np.random.default_rng(7)
def rep(t, x): v = x[g.integers(0, len(x), (20000, len(x)))].mean(1); print(f"{t}: {x.mean():+.4f} [{np.quantile(v,.025):+.4f},{np.quantile(v,.975):+.4f}] {(x>0).sum()}/{len(x)}")
o = []; err = 0; fin = []
for s in range(120, 130):
    y = np.asarray(D.load("lt_j1" if s < 125 else "lt_j2", s)[1]._Oracle__y_test); f = lambda p: f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0)
    A, z, k, ab = L("A3", s), L("LLM0", s)["probs"], L("LLM-note", s)["probs"], L("AB3", s)
    slm = n(A["probs"]**2/np.clip(z, 1e-12, None)); err = max(err, (slm.argmax(1) != A["pred_before"]).mean()); fin.append(np.isfinite(slm).all())
    o.append(dict(seed=s, A3note=f(np.sqrt(slm*k).argmax(1)), AB3=f(ab["pred"]), LLMnote=f(k.argmax(1)), LLM0=f(z.argmax(1))))
o = pd.DataFrame(o).set_index("seed"); print(o.round(4)); print(o.mean().round(4).to_dict(), "recovered SLM argmax mismatch vs pred_before (max)", err, "finite", all(fin))
rep("AB3 - A3+note", (o.AB3-o.A3note).values); rep("A3+note - LLM-note", (o.A3note-o.LLMnote).values)
for t, p, lo, hi in [("D2", "results_v3/dev_runs.csv", 110, 119), ("D1", "results_d1_confirm/runs.csv", 10, 19), ("lt_dev", "results_v4/dev_runs.csv", 100, 102), ("lt_j", "results_v4/judge_runs.csv", 120, 129)]:
    d = pd.read_csv(p); d = d[d.seed.between(lo, hi)].drop_duplicates(["method", "seed"]).pivot(index="seed", columns="method", values="macro_f1"); rep(f"{t} LLM-note - LLM0 ({d['LLM0'].mean():.3f}->{d['LLM-note'].mean():.3f})", (d["LLM-note"]-d["LLM0"]).values)
