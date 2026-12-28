"""Improvement round 3, stage 2 (IMPROVEMENT.md): frozen configs, judge sets lt_j1 (seeds
120-124) and lt_j2 (seeds 125-129), qwen3. Run once; resumable only for missing runs.
Writes judge_runs.csv, judge_config.json and preds_judge/ in results_v4/.
Usage: python scripts/round3_judge.py [--workers 5]
"""
import argparse
import hashlib
import json
import pathlib
import sys
from dataclasses import asdict, replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import round1 as R
import round2 as R2
import round3 as R3

ROOT = R.ROOT
OUT = R3.OUT
CSV = OUT / "judge_runs.csv"
PREDS = OUT / "preds_judge"
CONFIG = OUT / "judge_config.json"
STAGE = "judge"
SEEDS = {"lt_j1": tuple(range(120, 125)), "lt_j2": tuple(range(125, 130))}
_round1_worker = R.worker


class _Out:
    """round1.worker saves predictions to OUT / "preds"; send them to preds_judge/."""

    def __truediv__(self, name):
        return PREDS if name == "preds" else OUT / name


def _run(dataset, args):
    R.OUT, R.CSV, R.DATASET = _Out(), CSV, dataset
    _round1_worker(*args)


def worker_j1(*args):
    _run("lt_j1", args)


def worker_j2(*args):
    _run("lt_j2", args)


WORKERS = {"lt_j1": worker_j1, "lt_j2": worker_j2}


def selected():
    return json.loads((OUT / "selected.json").read_text(encoding="utf8"))


def configs():
    c = {m: R2.cfg_of(d) for m, d in selected()["chosen"].items()}
    ab3 = c["AB3"]
    c["AB3-noB"] = replace(ab3, note=False, note_all=False, note_in_prompt=False, clean_agree=False)
    c["AB3-nofuse"] = replace(ab3, fuse=False)
    return c


def jobs(dataset):
    return [(STAGE, m, c, s) for s in SEEDS[dataset] for m, c in configs().items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    PREDS.mkdir(parents=True, exist_ok=True)
    sha = selected()["code_sha"]
    assert R3.code_sha() == sha, "source differs from the one used in stage 1"
    frozen = {"code_sha": sha,
              "judge_script_sha": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
              "seeds": {d: list(s) for d, s in SEEDS.items()},
              "configs": {m: json.loads(R.config_json(c)) for m, c in configs().items()}}
    if CONFIG.exists():
        assert json.loads(CONFIG.read_text(encoding="utf8")) == frozen, "judge setup changed"
    else:
        assert not CSV.exists()
        CONFIG.write_text(json.dumps(frozen, indent=2), encoding="utf8")
    R.CSV = CSV
    llm = None
    for dataset in SEEDS:
        print(f"== {dataset}", flush=True)
        R.worker = WORKERS[dataset]
        pool = R.Pool(args.workers)
        pool.llm = llm                  # one LLM in the main process for both datasets
        pool.run(jobs(dataset))
        pool.close()
        llm = pool.llm
    assert R3.code_sha() == sha, "source changed during judge: results are void"
    rows = R.read_rows()
    assert len(rows) == 90 == len({(r["method"], r["seed"]) for r in rows})
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
