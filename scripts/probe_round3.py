"""D2 only, no new LLM calls. Recover the SLM distribution of each stored run and fuse it with the
LLM on 100% of the test set. Approximation: unselected samples have SLM probs without a note."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src import data as D
P = pathlib.Path("results_v3/preds"); rows = []
load = lambda m, s: np.load(next(P.glob(f"judge_{m}_????????_{s}.npz")))
nz = lambda p: p/np.clip(p.sum(1, keepdims=True), 1e-300, None)
for s in range(110, 120):
    y = np.asarray(D.load("d2", s)[1]._Oracle__y_test); f = lambda p: f1_score(y, p.argmax(1), average="macro", zero_division=0)
    L = {"note": load("LLM-note", s)["probs"].astype(float), "zs": load("LLM0", s)["probs"].astype(float)}
    r = {"seed": s, "LLM-note": f(L["note"]), "LLM-both(note*zs)": f(np.sqrt(L["note"]*L["zs"]))}
    for m, k in [("AB2","note"),("AB2-noA","note"),("AB2-noB","zs"),("A2","zs"),("B2","zs")]:
        q = load(m, s); p = q["probs"].astype(float); mk = q["mask"]; slm = p.copy()
        slm[mk] = nz(p[mk]**2/np.clip(L[k][mk], 1e-12, None)); r[m+"|slm"] = f(slm)
        r[m+"|own100"] = f(np.sqrt(slm*L[k])); r[m+"|note100"] = f(np.sqrt(slm*L["note"]))
        if m == "AB2":
            for w in (.3, .7): r[f"AB2|note100 w_slm={w}"] = f(np.clip(slm,1e-12,1)**w*np.clip(L["note"],1e-12,1)**(1-w))
            a, b = slm.argmax(1) == y, L["note"].argmax(1) == y
            r.update({"both right": (a&b).mean(), "only SLM": (a&~b).mean(), "only LLM": (~a&b).mean()})
    rows.append(r)
t = pd.DataFrame(rows).set_index("seed"); print(t.mean().round(4).to_string())
for a, b in [("AB2|note100","LLM-note"),("AB2|note100","AB2-noA|note100"),("AB2|note100","AB2|slm"),("AB2|note100","A2|own100"),("AB2|note100","A2|note100"),("AB2|note100","B2|note100")]:
    x = t[a]-t[b]; print(f"{a} - {b}: {x.mean():+.4f} {(x>0).sum()}/10")
