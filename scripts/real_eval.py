"""REAL_DATA_PLAN.md (frozen, V3): one evaluation on the 254 real participant transactions.
Resumable. This script never reads a label column or a note column; scoring is done only by
real_report.py.

Order: check / write frozen.json -> LLM (COT128 and ZERO of all rows, EMB-ZS (c) examples,
SYN generation from the class names) -> embeddings -> training (50 draws of FED-S and LOCAL-S,
5 SYN models) -> re-check hashes.

Privacy: everything that depends on a single transaction (LLM cache, embedding cache, pseudo
labels, generated reasoning, predictions) is written under results_real/private/. The log holds
counts only, and error messages of other libraries are withheld.

Usage: python scripts/real_eval.py [--llm qwen3|phi4mini] [--workers 6]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import control_two_call as C
import distill as X
import partial as P
import server_gen as G
from src import fl

OUT = ROOT / "results_real"
DATA_DIR = ROOT.parent / "code" / "dataset" / "EXPANDED_V2_DATASET_254"
PLAN = "REAL_DATA_PLAN.md"
PLAN_SHA = "072e9837b1bb8e4605740d1d65c8e2225d4bbc817e5242e5e9a0fc4c6449683a"
SCRIPTS = ("scripts/real_eval.py", "scripts/real_report.py", "tests/test_real_eval.py")
REUSED = ("scripts/partial.py", "scripts/server_gen.py", "scripts/control_two_call.py",
          "scripts/control_two_call_report.py", "scripts/distill.py", "scripts/distill_report.py",
          "scripts/round3.py")
TRANSACTIONS = "stage_b_transactions.csv"
CATEGORIES = "CATEGORY_DISTRIBUTION.csv"
# the third file holds labels and notes: it is only hashed here, never parsed
DATA_FILES = (TRANSACTIONS, CATEGORIES, "SPLIT_MANIFEST.csv",
              "stage_b_owner_notes_with_confirmed_labels.csv")
FED_SETTINGS = ROOT / "results_partial" / "selected.json"
SYN_SETTINGS = {"qwen3": ROOT / "results_server_gen" / "selected.json",
                "phi4mini": ROOT / "results_second_llm" / "selected.json"}
LLM_KEYS = tuple(SYN_SETTINGS)
SECOND_SCRIPT = "scripts/second_llm.py"
N_ROWS, N_PEOPLE, N_CLASSES, N_S = 254, 30, 14, 6
N_DRAWS, DRAW_SEED, INIT_SEED = 50, 7700, 7800
SYN_REPS, SYN_SEED = (0, 1, 2, 3, 4), 7600
LABEL_METHODS = ("COT128", "ZERO")
EXAMPLE_KIND = f"note:exclean{P.EXAMPLE_TOKENS}"


class SafeError(RuntimeError):
    """An error whose message is written by this code and holds no data of a participant."""


def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf8") as f:
        f.write(line + "\n")


def private():
    return OUT / "private"


def llm_dir(key):
    return private() / key


def labels_path(key, method):
    return llm_dir(key) / f"labels_{method}.npz"


def examples_path(key):
    return llm_dir(key) / "examples.json"


def raw_path(key, prompt, r, call):
    return llm_dir(key) / "raw" / f"raw_{prompt}_r{r}_c{call}.json"


def syn_path(key, prompt, r):
    return llm_dir(key) / "syn" / f"syn_{prompt}_r{r}.json"


def counts_path(key):
    return llm_dir(key) / "gen_counts.json"


def emb_zs_path(key):
    return llm_dir(key) / "preds" / "emb_zs.npz"


def draw_path(key, method, d):
    return llm_dir(key) / "preds" / f"{method}_d{d:02d}.npz"


def syn_pred_path(key, r):
    return llm_dir(key) / "preds" / f"SYN_r{r}.npz"


# ------------------------------------------------------------------ data (no labels, no notes)
def load_classes():
    """The 14 category names, sorted. Only the name column is read, not the counts."""
    t = pd.read_csv(DATA_DIR / CATEGORIES, usecols=["category"], encoding="utf-8-sig")
    classes = tuple(sorted(str(c).strip() for c in t["category"]))
    if len(classes) != N_CLASSES or len(set(classes)) != N_CLASSES:
        raise SafeError(f"expected {N_CLASSES} distinct category names, found {len(set(classes))}")
    return classes


def load_data():
    """-> dict of per-row arrays in file order: record, person (number of the participant in the
    sorted list of identifiers), text ('[debit] ' / '[credit] ' + description), desc."""
    t = pd.read_csv(DATA_DIR / TRANSACTIONS, encoding="utf-8-sig", keep_default_na=True,
                    usecols=["record_id", "participant_id", "Transaction Description",
                             "Credit Amount"])
    ids = t["participant_id"].astype(str)
    people = sorted(ids.unique())
    if (len(t), len(people), t["record_id"].nunique()) != (N_ROWS, N_PEOPLE, N_ROWS):
        raise SafeError(f"expected {N_ROWS} rows of {N_PEOPLE} participants with unique records, "
                        f"found {len(t)} rows, {len(people)} participants")
    desc = t["Transaction Description"].fillna("").astype(str).str.strip()
    # deviation 1 of the plan: a row with both amounts empty counts as a debit
    tag = np.where(t["Credit Amount"].notna(), "[credit] ", "[debit] ")
    number = {p: i for i, p in enumerate(people)}
    return dict(record=t["record_id"].astype(str).to_numpy(object),
                person=np.asarray([number[p] for p in ids], np.int64),
                text=np.asarray([a + b for a, b in zip(tag, desc)], object),
                desc=desc.to_numpy(object))


def draw_s(d):
    """Participant numbers of S (sorted) in draw d."""
    return np.sort(np.random.default_rng([DRAW_SEED, d]).permutation(N_PEOPLE)[:N_S])


def u_rows(person, d):
    return np.flatnonzero(~np.isin(person, draw_s(d)))


# ------------------------------------------------------------------ freezing
def read_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf8"))


write_json = G.write_json


def syn_setting(key):
    path = SYN_SETTINGS[key]
    if not path.exists():
        raise SafeError(f"SYN settings of {key} not found: {path} (finish that experiment first)")
    s = read_json(path)
    try:
        prompt = s["prompt"]
        best = s["per_prompt"][prompt]
        return prompt, float(best["lr"]), int(best["rounds"])
    except (KeyError, TypeError):
        raise SafeError(f"{path} has no 'prompt' / 'per_prompt' entry with lr and rounds") from None


def fed_settings():
    s = read_json(FED_SETTINGS)["selected"]
    return {m: (float(s[m]["lr"]), int(s[m]["rounds"])) for m in ("FED-S", "LOCAL-S")}


def current_hashes(key):
    syn_setting(key)        # fails here with a clear message when the file is missing
    files = (PLAN,) + SCRIPTS + REUSED
    if key != "qwen3":
        if not (ROOT / SECOND_SCRIPT).exists():
            raise SafeError(f"{SECOND_SCRIPT} is not available")
        files += (SECOND_SCRIPT,)
    h = {f: X.file_sha(ROOT / f) for f in files}
    for p in sorted((ROOT / "src").glob("*.py")):
        h[f"src/{p.name}"] = X.file_sha(p)
    for n in DATA_FILES:
        h[f"data/{n}"] = X.file_sha(DATA_DIR / n)
    h["settings/results_partial"] = X.file_sha(FED_SETTINGS)
    h[f"settings/syn_{key}"] = X.file_sha(SYN_SETTINGS[key])
    return h


def frozen_path(key):
    return OUT / "frozen.json" if key == "qwen3" else OUT / key / "frozen.json"


def verify_frozen(key):
    path = frozen_path(key)
    if not path.exists():
        raise SafeError(f"{path} does not exist")
    old, now = read_json(path)["hashes"], current_hashes(key)
    changed = sorted(k for k in set(old) | set(now) if old.get(k) != now.get(k))
    if changed:
        raise SafeError(f"STOP: files differ from frozen.json: {changed}")


def freeze(key):
    """Write frozen.json before the first run; afterwards only compare."""
    if X.file_sha(ROOT / PLAN) != PLAN_SHA:
        raise SafeError(f"{PLAN} differs from the frozen plan")
    path = frozen_path(key)
    if not path.exists():
        if llm_dir(key).exists() and any(p.is_file() for p in llm_dir(key).rglob("*")):
            raise SafeError(f"outputs of {key} exist without {path.name}")
        write_json(path, dict(llm=key, frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                              hashes=current_hashes(key)))
        log(f"{key}: frozen.json written")
    verify_frozen(key)


# ------------------------------------------------------------------ the LLM
def make_llm(key, cache_path):
    """The only place where a model is chosen."""
    if key == "qwen3":
        from src.llm import LLM
        return LLM("qwen3", cache_path=cache_path)
    try:
        import second_llm
    except ImportError:
        raise SafeError(f"{SECOND_SCRIPT} is not available") from None
    cls = getattr(second_llm, "Phi4Mini", None)
    if cls is None:
        raise SafeError(f"{SECOND_SCRIPT} has no class Phi4Mini")
    return cls(cache_path=cache_path)


def ensure_loaded(llm):
    if llm.model is None:
        C.wait_for_gpu()
        llm._load()


def gen_examples(llm, classes):
    """EMB-ZS (c): one greedy call per class name, cleaned with server_gen.clean_lines."""
    def compute(batch):
        with torch.inference_mode():
            inp = llm._encode(batch)
            out = llm.model.generate(**inp, max_new_tokens=P.EXAMPLE_TOKENS, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     pad_token_id=llm.tok.pad_token_id)
        new = out[:, inp["input_ids"].shape[1]:]
        eos = llm.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos)
        texts = llm.tok.batch_decode(new, skip_special_tokens=True)
        return [dict(text=t, ended=bool(eos & set(row))) for t, row in zip(texts, new.tolist())]

    prompts = [P.EXAMPLE_PROMPT.format(c) for c in classes]
    outputs = C.guarded(llm, lambda p: llm._run(EXAMPLE_KIND, list(p), compute),
                        EXAMPLE_KIND, prompts)
    return {c: G.clean_lines(o["text"], o["ended"]) for c, o in zip(classes, outputs)}


def generate_syn(llm, key, classes, prompt):
    """server_gen's generation from the class names only. A class with fewer than 30 lines is
    used as it is and recorded (REAL_DATA_PLAN.md)."""
    counts = {}
    for r in SYN_REPS:
        raws = []
        for call in range(G.N_CALLS):
            path, seed = raw_path(key, prompt, r, call), G.gen_seed(prompt, r, call)
            if not path.exists():
                ensure_loaded(llm)
                outputs, batches = G.sample_batch(llm, prompt, list(classes), seed)
                write_json(path, dict(prompt=prompt, rep=r, call=call, seed=seed,
                                      template=G.PROMPTS[prompt], batches=batches,
                                      outputs=outputs))
                log(f"  {key}: generated {path.name}, {sum(o['ended'] for o in outputs)}/"
                    f"{len(outputs)} ended")
            raw = read_json(path)
            if (raw["seed"], raw["template"]) != (seed, G.PROMPTS[prompt]) or \
                    [o["class"] for o in raw["outputs"]] != list(classes):
                raise SafeError(f"{path.name} does not match the current generation settings")
            raws.append(raw)
        data, n = G.build_syn(raws, list(classes))
        write_json(syn_path(key, prompt, r), data)
        counts[str(r)] = n
        short = {c: len(v) for c, v in data.items() if len(v) < G.MIN_LINES}
        total = sum(map(len, data.values()))
        if total == 0:
            raise SafeError(f"{key} {prompt} r{r}: no line was generated")
        log(f"  {key}: syn {prompt} r{r}: {total} lines"
            + (f", classes under {G.MIN_LINES}: {short}" if short else ""))
    return counts


def llm_stage(key, classes, data, llm_fn):
    """All model calls. Nothing but the class names and data['text'] reaches the model."""
    prompt = syn_setting(key)[0]
    llm_dir(key).mkdir(parents=True, exist_ok=True)
    done = [labels_path(key, m) for m in LABEL_METHODS] + [examples_path(key), counts_path(key)]
    done += [syn_path(key, prompt, r) for r in SYN_REPS]
    if all(p.exists() for p in done):
        return
    old = C.OUT, C.log, G.log
    C.OUT, C.log, G.log = OUT, log, log     # nothing is logged into an old result folder
    llm, second, old_second = None, None, None
    try:
        llm = llm_fn(key, llm_dir(key) / "llm_cache.sqlite")
        if key != "qwen3":      # loading the model hashes its weights and logs through these
            second = sys.modules.get("second_llm")
            if second is not None:
                old_second = second.OUT, second.log
                second.OUT, second.log = llm_dir(key), log
        texts = [str(t) for t in data["text"]]
        for method in LABEL_METHODS:
            if not labels_path(key, method).exists():
                t0 = time.time()
                out = C.Runner(llm, classes, texts, range(len(texts))).run(method)
                if not np.isfinite(out["probs"]).all():
                    raise SafeError(f"{key} {method}: non-finite probabilities")
                X.save_npz(labels_path(key, method), **out)
                log(f"{key} {method}: {len(texts)} rows in {time.time() - t0:.0f} s")
        if not examples_path(key).exists():
            examples = gen_examples(llm, classes)
            empty = [c for c, v in examples.items() if not v]
            if empty:
                raise SafeError(f"{key}: classes without an example line: {empty}")
            write_json(examples_path(key), examples)
            log(f"{key}: EMB-ZS examples {sum(map(len, examples.values()))} lines")
        if not (counts_path(key).exists()
                and all(syn_path(key, prompt, r).exists() for r in SYN_REPS)):
            write_json(counts_path(key), {prompt: generate_syn(llm, key, classes, prompt)})
    finally:
        if llm is not None:
            llm.unload()
        C.OUT, C.log, G.log = old
        if old_second is not None:
            second.OUT, second.log = old_second


# ------------------------------------------------------------------ training
def features(texts, encoder):
    return fl.build_features(encoder(list(texts)), np.zeros(len(texts)), np.zeros(len(texts)))


def emb_zs(key, classes, data, encoder):
    examples = read_json(examples_path(key))
    sims = P.cosine(encoder(list(data["text"])),
                    P.class_vectors("c", classes, encoder, examples))
    X.save_npz(emb_zs_path(key), sims=sims.astype(np.float64))


def draw_jobs(key, Xf, person, cot):
    """FED-S and LOCAL-S of every draw. A job holds the features and pseudo labels of the six
    clients of S and the features of U; client numbers are the participant numbers."""
    settings = fed_settings()
    jobs = []
    for d in range(N_DRAWS):
        te = u_rows(person, d)
        clients = [(int(k), Xf[person == k], np.asarray(cot)[person == k].copy())
                   for k in draw_s(d)]
        for method in ("FED-S", "LOCAL-S"):
            lr, rounds = settings[method]
            jobs.append(dict(kind=method, clients=clients, X_test=Xf[te], C=N_CLASSES,
                             seed=INIT_SEED + d, lr=lr, rounds=rounds, idx=te,
                             path=str(draw_path(key, method, d))))
    return jobs


def syn_jobs(key, classes, Xf, encoder):
    """One model per generated set, trained on generated lines only, predicting all rows."""
    prompt, lr, rounds = syn_setting(key)
    jobs = []
    for r in SYN_REPS:
        data = read_json(syn_path(key, prompt, r))
        lines = [s for c in classes for s in data[c]]
        y = np.repeat(np.arange(len(classes)), [len(data[c]) for c in classes])
        jobs.append(dict(kind="SYN", clients=[(0, features(lines, encoder), y)], X_test=Xf,
                         C=len(classes), seed=SYN_SEED + r, lr=lr, rounds=rounds,
                         idx=np.arange(len(Xf)), path=str(syn_pred_path(key, r))))
    return jobs


def run_job(job):
    t0 = time.time()
    kw = dict(seed=job["seed"], lr=job["lr"], snapshots=(job["rounds"],))
    Xt, K, n = job["X_test"], job["C"], job["rounds"]
    if job["kind"] == "LOCAL-S":
        probs = np.stack([P.fed_on([c], Xt, K, **kw)[n] for c in job["clients"]])
    else:
        probs = P.fed_on(job["clients"], Xt, K, **kw)[n]
    X.save_npz(job["path"], idx=job["idx"],
               client=np.asarray([c[0] for c in job["clients"]], np.int64),
               probs=probs.astype(np.float32))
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


# ------------------------------------------------------------------ pipeline
def pipeline(key="qwen3", workers=6, *, llm_fn=make_llm, encoder=None):
    if key not in LLM_KEYS:
        raise SafeError(f"unknown model key, choose from {LLM_KEYS}")
    freeze(key)
    classes, data = load_classes(), load_data()
    log(f"{key}: {len(data['text'])} rows, {N_PEOPLE} participants, {len(classes)} classes")
    llm_stage(key, classes, data, llm_fn)
    if encoder is None:
        from src.llm import Encoder
        encoder = Encoder(cache_path=private() / "emb_cache.sqlite")
    Xf = features(data["text"], encoder)
    if not emb_zs_path(key).exists():
        emb_zs(key, classes, data, encoder)
    cot = np.load(labels_path(key, "COT128"))["probs"].argmax(1)
    run_jobs(syn_jobs(key, classes, Xf, encoder) + draw_jobs(key, Xf, data["person"], cot), workers)
    verify_frozen(key)
    log(f"{key}: ALL DONE")


def guarded_main(fn):
    """Run fn; the message of a foreign exception may quote data, so only its type and the
    places in the code are shown."""
    try:
        fn()
    except SafeError as e:
        log(f"FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        where = " <- ".join(f"{pathlib.Path(f.filename).name}:{f.lineno}" for f in
                            reversed(traceback.extract_tb(e.__traceback__)))
        log(f"FAILED: {type(e).__name__} at {where} (message withheld)")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=LLM_KEYS, default="qwen3")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    def run():
        C.check_sha()
        log(f"start {args.llm}, pid {os.getpid()}")
        pipeline(args.llm, args.workers)
        C.check_sha()

    guarded_main(run)


if __name__ == "__main__":
    main()
