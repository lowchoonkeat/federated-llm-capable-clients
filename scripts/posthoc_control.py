"""Post hoc: two-call LLM predictions on the exact round 3 judge test splits, next to stored AB3 / AB3-noA."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src import data as D
r = pd.read_csv("results_v4/judge_runs.csv").pivot(index="seed", columns="method", values="macro_f1"); o = []
for s in range(120, 130):
    t = "lt_j1" if s < 125 else "lt_j2"; d = D.load_table(t); cl = sorted(d.label.unique()); y = d.label.map({c: i for i, c in enumerate(cl)}).to_numpy()
    te = D.group_split(d.group.to_numpy().astype(str), s)[1]; f = lambda m: f1_score(y[te], np.load(f"results_control/preds/{t}_{m}.npz", allow_pickle=True)["pred"][te], labels=np.unique(y[te]), average="macro", zero_division=0)
    o.append({"seed": s, **{m: f(m) for m in ("ZERO", "NOTE", "COT24", "COT128")}})
o = pd.DataFrame(o).set_index("seed").join(r[["LLM0", "LLM-note", "AB3", "AB3-noA", "SUP"]])
print(o.round(3).to_string()); print(o.mean().round(4).to_string()); print("max |ZERO-LLM0|, |NOTE-LLM-note|", (o.ZERO-o.LLM0).abs().max(), (o.NOTE-o["LLM-note"]).abs().max())
for a, b in (("COT24", "AB3"), ("COT128", "AB3"), ("COT24", "AB3-noA"), ("COT128", "AB3-noA")): x = o[a]-o[b]; print(a, "-", b, f"{x.mean():+.4f} {(x>0).sum()}/10")
