"""Improvement round 1 (IMPROVEMENT.md): D2, debug seeds 100-102, qwen3. Resumable.

D2 is now a development set: its truth is used here (outside method code) for scoring,
for choosing configurations and for the GMM diagnostic.

Processes: the main process is the only one that loads the LLM and the only one that
writes the CSV; CPU workers (1 torch thread each) send it their LLM requests.
Usage: python scripts/round1.py [--workers 5]
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import queue
import sys
import time
import traceback
from dataclasses import asdict, replace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from src.methods import METHODS, Config

OUT = ROOT / "results_v2"
CSV = OUT / "dev_runs.csv"
DATASET, LLM_KEY, SEEDS = "d2", "qwen3", (100, 101, 102)

COLUMNS = ["stage", "method", "seed", "rounds", "lr", "epochs", "prior_adjust", "noisy_kl",
           "b_entropy", "note_dropout", "fuse", "test_rule", "config", "macro_f1", "accuracy",
           "desc_macro_f1", "llm_calls", "llm_label_calls", "llm_note_calls", "test_llm_calls",
           "test_label_calls", "test_note_calls", "n_pred_classes", "gmm_round", "gmm_clean_frac",
           "gmm_acc_clean", "gmm_acc_noisy", "seconds"]


def config_json(cfg):
    return json.dumps(asdict(cfg), sort_keys=True)


def key_of(stage, method, cfg_json, seed):
    return (stage, method, cfg_json, int(seed))


def read_rows():
    if not CSV.exists():
        return []
    with open(CSV, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ workers
class RemoteLLM:
    def __init__(self, wid, requests, replies):
        self.wid, self.requests, self.replies = wid, requests, replies

    def _ask(self, kind, prompts, n):
        self.requests.put(("llm", self.wid, kind, list(prompts), n))
        ok, value = self.replies.get()
        if not ok:
            raise RuntimeError(value)
        return value

    def label_probs(self, prompts, n_classes):
        return self._ask("label", prompts, n_classes)

    def notes(self, prompts):
        return self._ask("note", prompts, 0)


def worker(wid, tasks, requests, replies):
    try:
        import torch
        from threadpoolctl import threadpool_limits
        from src import data as D
        from src.llm import Encoder
        from src.methods import run_method
        _limits = threadpool_limits(1)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True, warn_only=True)
        llm, encoder = RemoteLLM(wid, requests, replies), Encoder(device="cpu")
        splits = {}
        while True:
            task = tasks.get()
            if task is None:
                return
            stage, method, cfg, seed = task
            if seed not in splits:
                data, oracle = D.load(DATASET, seed)
                splits[seed] = (data, oracle,
                                oracle.dirichlet_partition(D.N_CLIENTS[DATASET], D.ALPHA, seed))
            data, oracle, parts = splits[seed]
            t0 = time.time()
            res = run_method(cfg, data, parts, llm=llm, encoder=encoder, seed=seed,
                             sup_labels=oracle.train_labels_for_sup() if cfg.true_labels else None,
                             device="cpu")
            seconds = time.time() - t0
            score = oracle.score(res["pred"])
            c, t = res["calls"], res["test_calls"]
            row = dict(stage=stage, method=method, seed=seed, config=config_json(cfg),
                       **{k: getattr(cfg, k) for k in
                          ("rounds", "lr", "epochs", "prior_adjust", "noisy_kl", "b_entropy",
                           "note_dropout", "fuse", "test_rule")},
                       macro_f1=score["macro_f1"], accuracy=score["accuracy"],
                       desc_macro_f1=score["desc_macro_f1"], llm_calls=c["llm_calls"],
                       llm_label_calls=c["llm_label_calls"], llm_note_calls=c["llm_note_calls"],
                       test_llm_calls=t["llm_calls"], test_label_calls=t["llm_label_calls"],
                       test_note_calls=t["llm_note_calls"],
                       n_pred_classes=len(np.unique(res["pred"])), seconds=round(seconds, 2))
            if "gmm_first" in res:      # diagnostic only, computed outside the method code
                g = res["gmm_first"]
                ok = g["pseudo"] == oracle.train_labels_for_sup()
                clean = g["clean"]
                row.update(gmm_round=g["round"], gmm_clean_frac=clean.mean(),
                           gmm_acc_clean=ok[clean].mean() if clean.any() else "",
                           gmm_acc_noisy=ok[~clean].mean() if (~clean).any() else "")
            h = hashlib.sha256(row["config"].encode()).hexdigest()[:8]
            np.savez_compressed(OUT / "preds" / f"{stage}_{method}_{h}_{seed}.npz",
                                pred=res["pred"], probs=res["probs"].astype(np.float32),
                                pred_before=res.get("pred_before", res["pred"]),
                                mask=res.get("mask", np.zeros(len(res["pred"]), bool)))
            requests.put(("done", wid, row))
    except Exception:
        requests.put(("error", wid, traceback.format_exc()))


# ------------------------------------------------------------------ main process
class Pool:
    def __init__(self, n):
        ctx = mp.get_context("spawn")
        self.tasks, self.requests = ctx.Queue(), ctx.Queue()
        self.replies = [ctx.Queue() for _ in range(n)]
        self.procs = [ctx.Process(target=worker, args=(i, self.tasks, self.requests, self.replies[i]),
                                  daemon=True) for i in range(n)]
        for p in self.procs:
            p.start()
        self.llm = None

    def run(self, jobs):
        """jobs: (stage, method, cfg, seed). Skips those already in the CSV."""
        done = {key_of(r["stage"], r["method"], r["config"], r["seed"]) for r in read_rows()}
        todo = [j for j in jobs if key_of(j[0], j[1], config_json(j[2]), j[3]) not in done]
        print(f"[{time.strftime('%H:%M:%S')}] {len(todo)} of {len(jobs)} runs to do", flush=True)
        for j in todo:
            self.tasks.put(j)
        left = len(todo)
        while left:
            try:
                msg = self.requests.get(timeout=10)
            except queue.Empty:
                if not all(p.is_alive() for p in self.procs):
                    raise SystemExit("a worker died without reporting")
                continue
            if msg[0] == "llm":
                _, wid, kind, prompts, n = msg
                if self.llm is None:
                    from src.llm import LLM
                    self.llm = LLM(LLM_KEY)
                try:
                    value = (self.llm.label_probs(prompts, n) if kind == "label"
                             else self.llm.notes(prompts))
                    self.replies[wid].put((True, value))
                except Exception:
                    self.replies[wid].put((False, traceback.format_exc()))
            elif msg[0] == "done":
                row = msg[2]
                new = not CSV.exists()
                with open(CSV, "a", newline="", encoding="utf8") as f:
                    w = csv.DictWriter(f, fieldnames=COLUMNS)
                    if new:
                        w.writeheader()
                    w.writerow(row)
                left -= 1
                print(f"[{time.strftime('%H:%M:%S')}] {row['stage']} {row['method']} "
                      f"seed={row['seed']} F1={row['macro_f1']:.3f} {row['seconds']:.0f}s "
                      f"left={left} new_llm={self.llm.generated if self.llm else 0}", flush=True)
            else:
                raise SystemExit(f"worker {msg[1]} failed:\n{msg[2]}")

    def close(self):
        for _ in self.procs:
            self.tasks.put(None)
        for p in self.procs:
            p.join(timeout=60)


# ------------------------------------------------------------------ the plan
def rows_for(stage, method, cfg):
    j = config_json(cfg)
    rows = {int(r["seed"]): r for r in read_rows()
            if r["stage"] == stage and r["method"] == method and r["config"] == j}
    assert sorted(rows) == list(SEEDS), (stage, method, sorted(rows))
    return [rows[s] for s in SEEDS]


def mean_f1(stage, method, cfg):
    return float(np.mean([float(r["macro_f1"]) for r in rows_for(stage, method, cfg)]))


def phase1_grid():
    return [Config(rounds=r, lr=lr, epochs=e, gmm_start=r // 3, cycles=(r // 3, 2 * r // 3))
            for r in (100, 200) for lr in (1e-3, 3e-3) for e in (2, 5)]


def pick_shared(scored):
    """scored: [(cfg, mean)]. Best mean; within < 0.005 of it take the cheaper (rounds*epochs)."""
    best = max(m for _, m in scored)
    near = [(c, m) for c, m in scored if best - m < 0.005]
    return min(near, key=lambda cm: (cm[0].rounds * cm[0].epochs, -cm[1]))[0]


def phase2_grids(shared):
    sh = {k: getattr(shared, k) for k in ("rounds", "lr", "epochs", "gmm_start", "cycles")}
    robust = [dict(prior_adjust=p, noisy_kl=k) for p in (False, True) for k in (0.5, 0.0)]
    return {
        "A-Fed": [replace(METHODS["A-Fed"], **sh, **g) for g in robust],
        "B-Auto": [replace(METHODS["B-Auto"], **sh, b_entropy=h, note_dropout=d)
                   for h in (0.65, 0.50) for d in (0.5, 0.2)],
        "AB": [replace(METHODS["AB"], **sh, **g, fuse=True, test_rule="entmargin") for g in robust],
    }


def final_configs(shared, chosen):
    zsd = shared
    sh = {k: getattr(shared, k) for k in ("rounds", "lr", "epochs", "gmm_start", "cycles")}
    return {
        "ZSD-FedAvg": zsd,
        "SUP": replace(METHODS["SUP"], **sh),
        "LLM0": METHODS["LLM0"],
        "ZSD+fuse": replace(zsd, fuse=True),
        "A-Fed+fuse": replace(chosen["A-Fed"], fuse=True),
        "B-Auto+fuse": replace(chosen["B-Auto"], fuse=True),
    }


def ablation_configs(ab):
    return {"AB-nonote": replace(ab, note=False),
            "AB-noagg": replace(ab, agg="fedavg"),
            "AB-noGMM": replace(ab, gmm=False),
            "AB-nofuse": replace(ab, fuse=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    pool = Pool(args.workers)
    selected = {}

    grid = phase1_grid()
    pool.run([("p1", "ZSD-FedAvg", c, s) for c in grid for s in SEEDS])
    shared = pick_shared([(c, mean_f1("p1", "ZSD-FedAvg", c)) for c in grid])
    selected["shared"] = asdict(shared)
    (OUT / "selected.json").write_text(json.dumps(selected, indent=2), encoding="utf8")
    print("shared:", selected["shared"], flush=True)

    grids = phase2_grids(shared)
    # interleave so LLM-bound and LLM-free runs overlap
    jobs = [("p2", m, grids[m][i], s) for i in range(4) for m in grids for s in SEEDS]
    pool.run(jobs)
    chosen = {m: max(g, key=lambda c: mean_f1("p2", m, c)) for m, g in grids.items()}
    selected.update({m: asdict(c) for m, c in chosen.items()})
    (OUT / "selected.json").write_text(json.dumps(selected, indent=2), encoding="utf8")
    print("selected:", {m: asdict(c) for m, c in chosen.items()}, flush=True)

    jobs = [("final", m, c, s) for m, c in final_configs(shared, chosen).items() for s in SEEDS]
    jobs += [("ablation", m, c, s) for m, c in ablation_configs(chosen["AB"]).items() for s in SEEDS]
    pool.run(jobs)
    pool.close()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
