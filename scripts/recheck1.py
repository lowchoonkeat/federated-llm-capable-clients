"""Frozen round-1 configurations on D2 seeds 103-109 (rule fixed in IMPROVEMENT.md before running)."""
import json, pathlib, sys
from dataclasses import replace
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import round1 as R
from src.methods import METHODS, Config
SEEDS = range(103, 110)
def main():
    s = json.loads((R.OUT / "selected.json").read_text(encoding="utf8"))
    cfg = {k: Config(**{**v, "cycles": tuple(v["cycles"])}) for k, v in s.items()}
    todo = {"AB": cfg["AB"], "A-Fed+fuse": replace(cfg["A-Fed"], fuse=True), "A-Fed": cfg["A-Fed"],
            "B-Auto+fuse": replace(cfg["B-Auto"], fuse=True), "B-Auto": cfg["B-Auto"], "LLM0": METHODS["LLM0"],
            "AB-loss": replace(cfg["AB"], select="loss"), "AB-noagg": replace(cfg["AB"], agg="fedavg")}
    pool = R.Pool(5)
    pool.run([("recheck", m, c, x) for x in SEEDS for m, c in todo.items()])
    pool.close()
    d = pd.read_csv(R.CSV); d = d[d.stage == "recheck"]
    t = d.pivot(index="seed", columns="method", values="macro_f1"); print(t.round(3).to_string())
    print("mean\n" + t.mean().round(4).to_string()); print("calls\n" + d.groupby("method").llm_calls.mean().round().to_string())
    rng = np.random.default_rng(0)
    for b in todo:
        if b == "AB": continue
        x = (t["AB"] - t[b]).to_numpy(); q = np.percentile(x[rng.integers(0, len(x), (10000, len(x)))].mean(1), [2.5, 97.5])
        print(f"AB - {b}: {x.mean():+.4f} CI [{q[0]:+.4f}, {q[1]:+.4f}] wins {(x>0).sum()}/{len(x)}")
if __name__ == "__main__": main()
