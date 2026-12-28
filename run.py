"""Resumable experiment runner: one row per (dataset, llm, seed, method)."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src import data as D
from src.llm import LLM, Encoder
from src.methods import METHODS, run_method

ROOT = Path(__file__).resolve().parent
COLUMNS = ["dataset", "llm", "seed", "method", "macro_f1", "accuracy", "desc_macro_f1",
           "desc_accuracy", "ece", "llm_calls", "llm_calls_unique", "llm_label_calls",
           "llm_note_calls", "test_triggered", "test_net_corrections", "train_queried",
           "train_net_corrections", "mult_min", "mult_max", "mult_abs_dev", "n_train",
           "n_test", "seconds", "device"]


def parse_seeds(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def done_keys(path):
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf8") as f:
        return {(r["dataset"], r["llm"], int(r["seed"]), r["method"]) for r in csv.DictReader(f)}


def device_default(dataset):
    """(device, torch threads) measured by scripts/bench_device.py."""
    f = ROOT / "results" / "device_benchmark.json"
    if not f.exists():
        return "cpu", 1
    c = json.loads(f.read_text())["chosen"][dataset]
    return c["device"], c["torch_threads"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="d1")
    ap.add_argument("--llm", default="qwen3")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    out_dir = Path(args.results)
    (out_dir / "preds").mkdir(parents=True, exist_ok=True)
    runs = out_dir / "runs.csv"
    limits = threadpool_limits(1)      # sklearn GMM: avoid OpenMP oversubscription
    torch.use_deterministic_algorithms(True, warn_only=True)
    llm, encoder = LLM(args.llm), Encoder()
    methods = args.methods.split(",")

    for name in args.datasets.split(","):
        device, threads = device_default(name)
        device = args.device or device
        torch.set_num_threads(threads)
        for seed in parse_seeds(args.seeds):
            data, oracle = D.load(name, seed)
            parts = oracle.dirichlet_partition(D.N_CLIENTS[name], D.ALPHA, seed)
            for method in methods:
                done = done_keys(runs)
                wanted = [method] + (["AB-testcheap"] if method == "AB" else [])
                if all((name, args.llm, seed, m) in done for m in wanted):
                    continue
                cfg = METHODS[method]
                t0 = time.time()
                res = run_method(cfg, data, parts, llm=llm, encoder=encoder, seed=seed,
                                 sup_labels=oracle.train_labels_for_sup() if cfg.true_labels else None,
                                 device=device)
                seconds = time.time() - t0
                entries = [(method, res)]
                if "testcheap" in res:
                    entries.append(("AB-testcheap", {**res, **res["testcheap"]}))
                for m, r in entries:
                    if (name, args.llm, seed, m) in done:
                        continue
                    row = dict(dataset=name, llm=args.llm, seed=seed, method=m,
                               **oracle.score(r["pred"], r["probs"]), **r["calls"],
                               n_train=len(data.train), n_test=len(data.test),
                               seconds=round(seconds, 2), device=device)
                    if "mask" in r:
                        row["test_triggered"] = int(r["mask"].sum())
                        row["test_net_corrections"] = oracle.net_corrections(
                            r["pred_before"], r["pred"], r["mask"])
                        row["train_queried"] = len(r["queried"])
                        row["train_net_corrections"] = oracle.train_net_corrections(
                            r["train_initial"], r["train_final"], r["queried"])
                        mults = np.concatenate([w[1] for w in r["weight_log"]])
                        row["mult_min"], row["mult_max"] = mults.min(), mults.max()
                        row["mult_abs_dev"] = np.abs(mults - 1).mean()
                    np.savez_compressed(
                        out_dir / "preds" / f"{name}_{args.llm}_{seed}_{m}.npz",
                        pred=r["pred"], probs=r["probs"].astype(np.float32),
                        pred_before=r.get("pred_before", r["pred"]),
                        mask=r.get("mask", np.zeros(len(r["pred"]), bool)))
                    new = not runs.exists()
                    with open(runs, "a", newline="", encoding="utf8") as f:
                        w = csv.DictWriter(f, fieldnames=COLUMNS)
                        if new:
                            w.writeheader()
                        w.writerow(row)
                    print(f"{name} {args.llm} seed={seed} {m}: ran in {seconds:.1f}s "
                          f"calls={row['llm_calls']} new_llm={llm.generated}", flush=True)


if __name__ == "__main__":
    main()
