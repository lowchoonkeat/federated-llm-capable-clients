import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src import data as D
R = pathlib.Path("results_v2"); d = pd.read_csv(R/"dev_runs.csv"); print(list(d.columns)); print(d.groupby(["stage","method"]).size().to_string())
print("datasets/seeds", set(d.get("dataset",["-"])), set(d.seed)); print(sorted(p.name for p in (R/"preds").iterdir())[:4], len(list((R/"preds").iterdir())))
Y = {s: D.load("d2", s)[1]._Oracle__y_test for s in (100,101,102)}
got = []
for p in (R/"preds").iterdir():
    s = next(int(x) for x in p.stem.replace("-","_").split("_") if x in ("100","101","102")); q = np.load(p)
    got.append(round(f1_score(Y[s], q["pred"], average="macro", zero_division=0), 5))
a = np.sort(got); b = np.sort(d.macro_f1.round(5)); print("sorted F1 match:", len(a)==len(b) and np.abs(a-b).max())
print(d[d.stage.astype(str).str.contains("final")].pivot_table(index="method", columns="seed", values="macro_f1").round(3).to_string())
