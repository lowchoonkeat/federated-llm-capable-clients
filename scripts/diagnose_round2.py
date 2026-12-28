"""Diagnosis from saved D2 development predictions (seeds 103-109); truth used for inspection only."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src import data as D
P = pathlib.Path("results_v2/preds"); f = lambda y,p: f1_score(y,p,average="macro",zero_division=0)
rows=[]; rec={}
for s in range(103,110):
    data, o = D.load("d2", s); y=o._Oracle__y_test
    q={m: np.load(next(P.glob(f"recheck_{m}_*_{s}.npz"))) for m in ["AB","AB-loss","AB-noagg","A-Fed","A-Fed+fuse","B-Auto+fuse","LLM0"]}
    L=q["LLM0"]["pred"]; Lp=q["LLM0"]["probs"]
    for m in ["AB","AB-loss","AB-noagg","A-Fed+fuse","B-Auto+fuse"]:
        z=q[m]; k=z["mask"]; b=z["pred_before"]; a=z["pred"]
        rows.append(dict(m=m,s=s,base_F1=f(y,b),final_F1=f(y,a),acc_untrig=(a[~k]==y[~k]).mean(),before_trig=(b[k]==y[k]).mean(),after_trig=(a[k]==y[k]).mean(),llm_trig=(L[k]==y[k]).mean(),
            llm_untrig=(L[~k]==y[~k]).mean(),either_right=((a==y)|(L==y)).mean(),disagree=(b!=L).mean()))
    for m in ("AB","A-Fed+fuse","LLM0"):
        rec.setdefault(m,[]).append([ (q[m]["pred"][y==c]==c).mean() if (y==c).any() else np.nan for c in range(len(data.classes))])
print(pd.DataFrame(rows).drop(columns="s").groupby("m").mean().round(3).to_string())
print(pd.DataFrame({m:np.nanmean(v,0) for m,v in rec.items()},index=data.classes).round(2).to_string())
d=pd.read_csv("results_v2/dev_runs.csv"); print(d[d.stage=="recheck"].groupby("method")[["llm_calls","test_llm_calls","gmm_clean_frac","gmm_acc_clean","gmm_acc_noisy"]].mean().round(3).to_string())
