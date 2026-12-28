"""SERVER_GEN_PLAN.md (frozen): the server generates training data with the LLM from the class
names alone (SYN-CLS). Resumable.

Order: LLM generation -> development grid on lt_dev -> freeze selected.json -> judging runs on
lt_p1/lt_p2 -> re-check hashes. Scoring of the judging runs is done only by
server_gen_report.py. True labels are used here only to score the development grid.
Everything is written under results_server_gen/; results_partial/ is only read.
Usage: python scripts/server_gen.py [--workers 6]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import re
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import control_two_call as C
import distill as X
import partial as P
from src import fl

OUT = ROOT / "results_server_gen"
PLAN_SHA = "97fd87d77371a6a1eaac3e7117ab3dfe9d67b11597a4fed69d2c1a784471f6cf"
PROMPTS = {
    "G1": ('List 30 different example bank transaction descriptions for the category "{}". '
           "One per line, no numbering."),
    "G2": ('List 30 different realistic raw bank statement lines for the category "{}". '
           "Start each line with [debit] or [credit]. Use many different real merchant or payer "
           "names, and vary the style as real statements do: capital letters, store numbers, "
           "reference codes, cities, payment processor prefixes. One per line, no numbering."),
}
N_CALLS, KEEP, MIN_LINES, MAX_NEW = 10, 200, 30, 768
TEMPERATURE, TOP_P, TOP_K = 0.8, 0.95, 0
REPS = (0, 1, 2, 3, 4)
ROUNDS = (5, 20, 50, 100, 200)
LRS = (1e-3, 3e-3)
BULLET = re.compile(r"^(?:\d+[.)]|[-*•])\s+")
HASHED = ("SERVER_GEN_PLAN.md", "scripts/server_gen.py", "scripts/server_gen_report.py",
          "scripts/partial.py", "scripts/partial_report.py", "scripts/distill.py",
          "scripts/distill_report.py", "scripts/control_two_call.py",
          "scripts/control_two_call_report.py")


def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf8") as f:
        f.write(line + "\n")


def write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf8"))


def raw_path(prompt, r, call):
    return OUT / "llm" / f"raw_{prompt}_r{r}_c{call}.json"


def syn_path(prompt, r):
    return OUT / "llm" / f"syn_{prompt}_r{r}.json"


def counts_path(prompt, r):
    return OUT / "llm" / f"counts_{prompt}_r{r}.json"


def dev_path(prompt, lr, r):
    return OUT / "preds" / f"dev_{prompt}_lr{lr:g}_r{r}.npz"


def judge_path(name, prompt, r):
    return OUT / "preds" / f"judge_{name}_{prompt}_r{r}.npz"


# ------------------------------------------------------------------ generation (class names only)
def gen_seed(prompt, r, call):
    return 8000 + 1000 * list(PROMPTS).index(prompt) + 100 * r + call


def load_llm():
    from src.llm import LLM
    C.OUT, C.log = OUT, log             # wait_for_gpu() logs into results_server_gen
    C.wait_for_gpu()
    llm = LLM("qwen3", cache_path=":memory:")       # the old LLM cache is not opened
    llm._load()
    return llm


def sample_batch(llm, prompt, classes, seed):
    """One sampled call per class name. -> [{class, text, ended}], batch sizes used.
    The batch is halved (same seed again for each half) only when memory runs out."""
    oom = False
    try:
        with torch.inference_mode():
            inp = llm._encode([PROMPTS[prompt].format(c) for c in classes])
            torch.manual_seed(seed)
            out = llm.model.generate(**inp, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
                                     top_k=TOP_K, max_new_tokens=MAX_NEW,
                                     pad_token_id=llm.tok.pad_token_id)
    except Exception as e:
        if "out of memory" not in str(e).lower() or len(classes) <= 1:
            raise
        oom = True
    if oom:                             # outside except: the traceback no longer holds tensors
        inp = out = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        half = len(classes) // 2
        log(f"  out of memory on {len(classes)} prompts, split into {half} + {len(classes) - half}")
        a, na = sample_batch(llm, prompt, classes[:half], seed)
        b, nb = sample_batch(llm, prompt, classes[half:], seed)
        return a + b, na + nb
    new = out[:, inp["input_ids"].shape[1]:]
    eos = llm.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    ended = [bool(eos & set(row)) for row in new.tolist()]
    texts = llm.tok.batch_decode(new, skip_special_tokens=True)
    return [dict({"class": c}, text=t, ended=f) for c, t, f in zip(classes, texts, ended)], \
        [len(classes)]


def clean_lines(text, ended):
    """An output cut at the token limit loses its last line."""
    lines = text.split("\n") if ended else text.rstrip().split("\n")[:-1]
    lines = [BULLET.sub("", s.strip()).strip() for s in lines]
    return [s for s in lines if s]


def build_syn(raws, classes):
    """raws in call order -> {class: lines}, {class: counts}. Lower-case dedup, first KEEP."""
    lines = {c: [] for c in classes}
    for raw in raws:
        for o in raw["outputs"]:
            lines[o["class"]] += clean_lines(o["text"], o["ended"])
    data, counts = {}, {}
    for c in classes:
        first = {}
        for s in lines[c]:
            first.setdefault(s.lower(), s)
        data[c] = list(first.values())[:KEEP]
        counts[c] = dict(before=len(lines[c]), unique=len(first), kept=len(data[c]))
    return data, counts


def generate(classes, llm_fn=load_llm):
    """Raw outputs and cleaned data of every (prompt, repetition). Receives class names only."""
    classes, llm = list(classes), None
    for prompt in PROMPTS:
        for r in REPS:
            if syn_path(prompt, r).exists():
                continue
            raws = []
            for call in range(N_CALLS):
                path, seed = raw_path(prompt, r, call), gen_seed(prompt, r, call)
                if not path.exists():
                    if llm is None:
                        llm = llm_fn()
                    t0 = time.time()
                    outputs, batches = sample_batch(llm, prompt, classes, seed)
                    write_json(path, dict(prompt=prompt, rep=r, call=call, seed=seed,
                                          template=PROMPTS[prompt], batches=batches,
                                          outputs=outputs))
                    log(f"  generated {path.name}: {sum(o['ended'] for o in outputs)}/"
                        f"{len(outputs)} ended, {time.time() - t0:.0f} s")
                raw = read_json(path)
                assert (raw["seed"], raw["template"]) == (seed, PROMPTS[prompt]) and \
                    [o["class"] for o in raw["outputs"]] == classes, f"{path.name} does not match"
                raws.append(raw)
            data, counts = build_syn(raws, classes)
            write_json(counts_path(prompt, r), counts)
            short = {c: len(v) for c, v in data.items() if len(v) < MIN_LINES}
            if short:
                log(f"STOP {prompt} r{r}: classes under {MIN_LINES} lines: {short}")
                raise RuntimeError(f"{prompt} r{r}: fewer than {MIN_LINES} lines: {short}")
            write_json(syn_path(prompt, r), data)
            log(f"syn {prompt} r{r}: {sum(map(len, data.values()))} lines")
    if llm is not None and hasattr(llm, "unload"):
        llm.unload()


# ------------------------------------------------------------------ training
def syn_arrays(prompt, r, classes, encoder):
    """Features and labels of the generated data, for the classes of one table (in its order)."""
    data = read_json(syn_path(prompt, r))
    texts = [s for c in classes for s in data[c]]
    y = np.repeat(np.arange(len(classes)), [len(data[c]) for c in classes])
    return fl.build_features(encoder(texts), np.zeros(len(texts)), np.zeros(len(texts))), y


def job_of(syn, X_test, n_classes, r, lr, snapshots, path):
    return dict(X=syn[0], y=syn[1], X_test=X_test, C=n_classes, seed=7600 + r, lr=lr,
                snapshots=tuple(snapshots), path=str(path))


def dev_jobs(encoder):
    classes, _, _, Xf = P.features(P.DEV, encoder)     # the dev labels are dropped here
    jobs = []
    for prompt in PROMPTS:
        for r in REPS:
            syn = syn_arrays(prompt, r, classes, encoder)
            jobs += [job_of(syn, Xf, len(classes), r, lr, ROUNDS, dev_path(prompt, lr, r))
                     for lr in LRS]
    return jobs


def judge_jobs(encoder, per_prompt):
    jobs = []
    for name in P.JUDGE:
        classes, _, _, Xf = P.features(name, encoder)
        for prompt in PROMPTS:
            s = per_prompt[prompt]
            jobs += [job_of(syn_arrays(prompt, r, classes, encoder), Xf, len(classes), r, s["lr"],
                            (s["rounds"],), judge_path(name, prompt, r)) for r in REPS]
    return jobs


def run_job(job):
    t0 = time.time()
    out = P.fed_on([(0, job["X"], job["y"])], job["X_test"], job["C"], seed=job["seed"],
                   lr=job["lr"], snapshots=job["snapshots"])
    X.save_npz(job["path"], **{f"probs{r}": p.astype(np.float32) for r, p in out.items()})
    return job["path"], time.time() - t0


def run_jobs(jobs, workers):
    todo = [j for j in jobs if not pathlib.Path(j["path"]).exists()]
    log(f"training: {len(todo)} of {len(jobs)} runs to do, {workers} processes")
    if not todo:
        return
    t0 = time.time()
    if workers == 0:        # in-process (tests)
        for j in todo:
            run_job(j)
    else:
        with mp.get_context("spawn").Pool(workers, initializer=X.init_worker) as pool:
            for n, (path, sec) in enumerate(pool.imap_unordered(run_job, todo), 1):
                log(f"  [{n}/{len(todo)}] {pathlib.Path(path).name} {sec:.0f} s")
    log(f"training done in {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ development and freezing
def pick_setting(rows):
    """rows: dicts with prompt, lr, rounds, f1. Best F1; ties: fewer rounds, smaller lr, G1."""
    return min(rows, key=lambda r: (-round(r["f1"], 12), r["rounds"], r["lr"], r["prompt"]))


def select_on_dev():
    classes, y, _, _ = P.load_table(P.DEV)
    scores = []
    for prompt in PROMPTS:
        for lr in LRS:
            z = [np.load(dev_path(prompt, lr, r)) for r in REPS]
            for rounds in ROUNDS:
                f1 = [X.macro_f1(y, x[f"probs{rounds}"], len(classes)) for x in z]
                scores.append(dict(prompt=prompt, lr=lr, rounds=rounds, f1=float(np.mean(f1))))
    per_prompt = {p: pick_setting([r for r in scores if r["prompt"] == p]) for p in PROMPTS}
    return dict(per_prompt=per_prompt, prompt=pick_setting(scores)["prompt"], dev_scores=scores)


def files_sha(paths):
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda p: p.name):
        h.update(f"{p.name} {X.file_sha(p)}\n".encode())
    return h.hexdigest()


def current_hashes():
    h = {f: X.file_sha(ROOT / f) for f in HASHED}
    h["src"] = C.check_sha()
    for n in P.JUDGE:
        h[f"results_partial/tables/{n}.csv"] = X.file_sha(P.OUT / "tables" / f"{n}.csv")
    for f in ("selected.json", "summary.csv"):
        h[f"results_partial/{f}"] = X.file_sha(P.OUT / f)
    preds = list((P.OUT / "preds").glob("judge_*"))
    assert preds, "no PARTIAL judging predictions"
    h["results_partial/preds/judge_*"] = files_sha(preds)
    for p in sorted((OUT / "llm").glob("syn_*.json")):
        h[f"llm/{p.name}"] = X.file_sha(p)
    return h


def assert_not_run():
    """Before freezing no prediction of a judging table may exist."""
    found = [p.name for p in (OUT / "preds").glob("judge_*")]
    assert not found, f"lt_p1/lt_p2 were run before freezing: {found[:5]}"


def freeze(result):
    path = OUT / "selected.json"
    assert not path.exists()
    assert_not_run()
    missing = [syn_path(p, r).name for p in PROMPTS for r in REPS if not syn_path(p, r).exists()]
    assert not missing, f"generated data missing: {missing}"
    result = dict(result, hashes=current_hashes(), frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf8")
    (OUT / "selected.sha256").write_text(X.file_sha(tmp), encoding="utf8")
    os.replace(tmp, path)       # the hash is on disk before selected.json appears
    log(f"selected.json frozen: prompt {result['prompt']} {result['per_prompt']}")


def verify_frozen():
    path = OUT / "selected.json"
    assert X.file_sha(path) == (OUT / "selected.sha256").read_text(encoding="utf8"), \
        "selected.json changed"
    s = read_json(path)
    now = current_hashes()
    assert now == s["hashes"], f"files changed after freezing: " \
        f"{[k for k in set(now) | set(s['hashes']) if now.get(k) != s['hashes'].get(k)]}"
    return s


def check_plan():
    assert X.file_sha(ROOT / "SERVER_GEN_PLAN.md") == PLAN_SHA, "SERVER_GEN_PLAN.md changed"


# ------------------------------------------------------------------ pipeline
def pipeline(workers, *, llm_fn=load_llm, encoder=None):
    check_plan()
    frozen = (OUT / "selected.json").exists()
    if not frozen:
        assert_not_run()
        generate(P.load_table(P.DEV)[0], llm_fn)       # class names are all that is passed on
    if encoder is None:
        from src.llm import Encoder
        encoder = Encoder()
    if not frozen:
        run_jobs(dev_jobs(encoder), workers)
        freeze(select_on_dev())
    s = verify_frozen()
    run_jobs(judge_jobs(encoder, s["per_prompt"]), workers)
    verify_frozen()
    log("ALL DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    check_plan()
    sha = C.check_sha()
    log(f"start, src sha {sha}, pid {os.getpid()}")
    pipeline(args.workers)
    C.check_sha()


if __name__ == "__main__":
    main()
