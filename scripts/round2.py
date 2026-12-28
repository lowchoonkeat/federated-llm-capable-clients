"""Improvement round 2 (IMPROVEMENT.md): D2, qwen3. tune (seeds 100-102) -> judge (110-119).
Resumable; reuses the process pool of round1.py and writes only to results_v3/.
Once judge rows exist, a changed source file aborts the run (the judge stage is frozen).
Usage: python scripts/round2.py [--workers 5]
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
from src.methods import METHODS, Config

ROOT = R.ROOT
OUT = ROOT / "results_v3"
TUNE_SEEDS = (100, 101, 102)
JUDGE_SEEDS = tuple(range(110, 120))
FROZEN = ("src/__init__.py", "src/data.py", "src/fl.py", "src/llm.py", "src/methods.py",
          "src/oracle.py", "scripts/round1.py", "scripts/round2.py")
_round1_worker = R.worker


def worker(*args):
    R.OUT, R.CSV = OUT, OUT / "dev_runs.csv"
    _round1_worker(*args)


def cfg_of(d):
    return Config(**{**d, "cycles": tuple(d["cycles"])})


def round1_selected():
    s = json.loads((ROOT / "results_v2" / "selected.json").read_text(encoding="utf8"))
    return {k: cfg_of(v) for k, v in s.items()}


def tune_grids(r1):
    ab2 = [replace(r1["AB"], agg="fedavg", note_all=True, note_in_prompt=True,
                   clean_agree=c, note_feature=f) for c in (False, True) for f in (True, False)]
    a2 = [replace(r1["A-Fed"], cycle_budget=0.5, test_budget=0.6, fuse=True,
                  prior_adjust=p, noisy_kl=k) for p in (False, True) for k in (0.5, 0.0)]
    b2 = [replace(r1["B-Auto"], select="none", note_all=True, fuse=True, agg=g, note_dropout=d)
          for d in (0.5, 0.2) for g in ("bheur", "fedavg")]
    return {"AB2": ab2, "A2": a2, "B2": b2}


def judge_configs(r1, chosen):
    ab2 = chosen["AB2"]
    return {
        "AB2": ab2, "A2": chosen["A2"], "B2": chosen["B2"],
        "AB2-noA": replace(ab2, gmm=False, relabel=False, select="none", clean_agree=False),
        "AB2-noB": replace(ab2, note=False, note_all=False, note_in_prompt=False, clean_agree=False),
        "AB2-labelonly": replace(ab2, note_in_prompt=False, note_feature=True, clean_agree=False),
        "AB2-nofuse": replace(ab2, fuse=False),
        "LLM0": METHODS["LLM0"],
        "LLM-note": Config(llm_only=True, note=True, note_in_prompt=True),
        "A-Fed+fuse": replace(r1["A-Fed"], fuse=True),
        "B-Auto+fuse": replace(r1["B-Auto"], fuse=True),
        "SUP": replace(METHODS["SUP"], **{k: getattr(r1["shared"], k) for k in
                                          ("rounds", "lr", "epochs", "gmm_start", "cycles")}),
        "ZSD-FedAvg": r1["shared"],
    }


def code_sha():
    h = hashlib.sha256()
    for f in FROZEN:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()


def mean_f1(method, cfg):
    j = R.config_json(cfg)
    r = {int(x["seed"]): float(x["macro_f1"]) for x in R.read_rows()
         if x["stage"] == "tune" and x["method"] == method and x["config"] == j}
    assert sorted(r) == list(TUNE_SEEDS), (method, sorted(r))
    return float(np.mean([r[s] for s in TUNE_SEEDS]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    R.OUT, R.CSV, R.worker = OUT, OUT / "dev_runs.csv", worker
    sel_file = OUT / "selected.json"
    sha = code_sha()
    judged = [r for r in R.read_rows() if r["stage"] == "judge"]
    if judged and json.loads(sel_file.read_text(encoding="utf8"))["code_sha"] != sha:
        raise SystemExit("source changed after judge rows were written: the judge stage is void")
    r1 = round1_selected()
    grids = tune_grids(r1)
    pool = R.Pool(args.workers)
    pool.run([("tune", m, grids[m][i], s) for i in range(4) for s in TUNE_SEEDS for m in grids])
    chosen = {m: max(g, key=lambda c: mean_f1(m, c)) for m, g in grids.items()}  # tie: first
    configs = judge_configs(r1, chosen)
    assert code_sha() == sha, "source changed during tune"
    sel_file.write_text(json.dumps({"code_sha": sha, "chosen": {m: asdict(c) for m, c in chosen.items()},
                                    "judge": {m: asdict(c) for m, c in configs.items()}}, indent=2),
                        encoding="utf8")
    print("JUDGE configs frozen", sha, flush=True)
    pool.run([("judge", m, c, s) for s in JUDGE_SEEDS for m, c in configs.items()])
    assert code_sha() == sha, "source changed during judge: results are void"
    pool.close()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
