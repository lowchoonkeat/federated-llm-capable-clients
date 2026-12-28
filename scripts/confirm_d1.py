"""D1 confirmation (IMPROVEMENT.md, "D1 确认方案"): frozen round-2 judge configs plus AB2-gmm,
seeds 10-19, run once. Resumable (only missing runs are done). Writes only to results_d1_confirm/.
Usage: python scripts/confirm_d1.py [--workers 5]
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time
from dataclasses import replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import round1 as R
import round2
from src import data as D

OUT = R.ROOT / "results_d1_confirm"
CSV = OUT / "runs.csv"
MANIFEST = OUT / "manifest_before.json"
STAGE, SEEDS = "confirm", tuple(range(10, 20))
_round1_worker = R.worker


def point_round1_at_d1():
    R.DATASET, R.OUT, R.CSV = "d1", OUT, CSV
    g = _round1_worker.__globals__
    assert (g["DATASET"], g["OUT"], g["CSV"], g["LLM_KEY"]) == ("d1", OUT, CSV, "qwen3")
    assert D.N_CLIENTS[g["DATASET"]] == 20


def worker(*args):          # runs in the spawned child, which re-imports the modules
    point_round1_at_d1()
    _round1_worker(*args)


def frozen():
    sel = json.loads((round2.OUT / "selected.json").read_text(encoding="utf8"))
    assert round2.code_sha() == sel["code_sha"], "source hash differs from the frozen one: abort"
    configs = {m: round2.cfg_of(c) for m, c in sel["judge"].items()}
    assert len(configs) == 13
    configs["AB2-gmm"] = replace(configs["AB2"], clean_agree=False)
    return sel["code_sha"], configs


def manifest():
    files = [p for d in ("results", "results_v2", "results_v3", "tests")
             for p in (R.ROOT / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    files += [R.ROOT / f for f in ("PROTOCOL.md", "IMPROVEMENT.md", "scripts/round2_report.py",
                                   *round2.FROZEN)]
    return {p.relative_to(R.ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(files))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    sha, configs = frozen()
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    if not MANIFEST.exists():
        MANIFEST.write_text(json.dumps(manifest(), indent=1), encoding="utf8")
    point_round1_at_d1()
    R.worker = worker
    print(f"=== start {time.strftime('%Y-%m-%d %H:%M:%S')} code_sha={sha}", flush=True)
    for m, c in configs.items():
        print(m, R.config_json(c), flush=True)
    for s in SEEDS:
        data, _ = D.load("d1", s)
        print(f"seed={s} train={len(data.train)} test={len(data.test)} "
              f"classes={len(data.classes)} clients={D.N_CLIENTS['d1']}", flush=True)
    pool = R.Pool(args.workers)
    pool.run([(STAGE, m, c, s) for s in SEEDS for m, c in configs.items()])
    pool.close()
    assert round2.code_sha() == sha, "source changed during the run: results are void"
    assert manifest() == json.loads(MANIFEST.read_text(encoding="utf8")), "protected files changed"
    print(f"ALL DONE {time.strftime('%Y-%m-%d %H:%M:%S')} (hashes unchanged)", flush=True)


if __name__ == "__main__":
    main()
