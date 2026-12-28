"""Improvement round 3, stage 1 (IMPROVEMENT.md): long-tailed development set lt_dev,
seeds 100-102, qwen3. Resumable; reuses the process pool of round1.py and writes only to
results_v4/. Once rows exist, a changed source file aborts the run. lt_j1 / lt_j2 are
never loaded here.
Usage: python scripts/round3.py [--workers 5]
"""
import argparse
import hashlib
import json
import pathlib
import sys
from dataclasses import asdict, replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np

import round1 as R
import round2 as R2

ROOT = R.ROOT
OUT = ROOT / "results_v4"
DATASET, SEEDS, STAGE = "lt_dev", (100, 101, 102), "dev"
GRID_METHODS = {"AB3": "AB2", "A3": "A2", "B3": "B2", "AB3-noA": "AB2-noA"}
LA, BUDGETS = (0.0, 1.0), (0.3, 1.0)
FROZEN = ("src/__init__.py", "src/data.py", "src/fl.py", "src/llm.py", "src/methods.py",
          "src/oracle.py", "scripts/round1.py", "scripts/round2.py", "scripts/round3.py",
          "results_v3/selected.json")
_round1_worker = R.worker


def worker(*args):
    R.OUT, R.CSV, R.DATASET = OUT, OUT / "dev_runs.csv", DATASET
    _round1_worker(*args)


def base_configs():
    s = json.loads((ROOT / "results_v3" / "selected.json").read_text(encoding="utf8"))
    return {k: R2.cfg_of(v) for k, v in s["judge"].items()}


def grids():
    """method -> list of configs, in tie-break order (20 configs in total)."""
    base = base_configs()
    out = {m: [replace(base[b], la=a, test_budget=t) for a in LA for t in BUDGETS]
           for m, b in GRID_METHODS.items()}
    assert all(c.fuse for g in out.values() for c in g)
    out["LLM0"] = [base["LLM0"]]
    out["LLM-note"] = [base["LLM-note"]]
    out["SUP"] = [replace(base["SUP"], la=a) for a in LA]
    return out


def jobs():
    g = grids()
    return [(STAGE, m, g[m][i], s) for i in range(4) for s in SEEDS for m in g if i < len(g[m])]


def code_sha():
    h = hashlib.sha256()
    for f in FROZEN:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()


def scores(method, cfg):
    """Per-seed rows of one configuration."""
    j = R.config_json(cfg)
    rows = [x for x in R.read_rows() if x["method"] == method and x["config"] == j]
    r = {int(x["seed"]): x for x in rows}
    assert len(rows) == len(SEEDS) and sorted(r) == list(SEEDS), (method, len(rows), sorted(r))
    return [r[s] for s in SEEDS]


def mean_f1(method, cfg):
    return float(np.mean([float(r["macro_f1"]) for r in scores(method, cfg)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    R.OUT, R.CSV, R.worker = OUT, OUT / "dev_runs.csv", worker
    sha, sha_file = code_sha(), OUT / "code_sha.txt"
    if R.read_rows() and sha_file.read_text(encoding="utf8") != sha:
        raise SystemExit("source changed after rows were written: move results_v4 aside")
    sha_file.write_text(sha, encoding="utf8")
    todo = jobs()
    pool = R.Pool(args.workers)
    pool.run(todo)
    pool.close()
    assert code_sha() == sha, "source changed during the run: results are void"
    assert len(R.read_rows()) == len(todo) == 60
    g = grids()
    chosen = {m: max(c, key=lambda x, m=m: mean_f1(m, x)) for m, c in g.items()}  # tie: first
    (OUT / "selected.json").write_text(json.dumps(
        {"code_sha": sha, "dataset": DATASET, "seeds": SEEDS,
         "chosen": {m: asdict(c) for m, c in chosen.items()},
         "mean_macro_f1": {m: mean_f1(m, c) for m, c in chosen.items()}}, indent=2), encoding="utf8")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
