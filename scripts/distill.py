"""DISTILL_PLAN.md (frozen): LLM pseudo-labels, federated small model. Resumable.

Order: build lt_k1/lt_k2 tables -> LLM on lt_dev -> development grid on lt_dev -> freeze
selected.json -> LLM on lt_k1/lt_k2 -> judging runs -> timing. Scoring of the judging runs is
done only by distill_report.py. True labels are used here for: folds, the Dirichlet client
split, SUP, and scoring the development grid.
Usage: python scripts/distill.py [--workers 6]
"""
import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import control_two_call as C
import control_two_call_report as CR
from src import data as D
from src import fl
from src.methods import stable_seed
from src.oracle import Oracle

OUT = ROOT / "results_distill"
JUDGE = ("lt_k1", "lt_k2")
DEV = "lt_dev"
SPLIT_SEED = 5026
K_SEEDS = {"lt_k1": 5100, "lt_k2": 5101}
FOLD_SEEDS = {"lt_k1": 5200, "lt_k2": 5201, "lt_dev": 5202}
N_FOLDS, REPS = 5, (0, 1, 2)
N_CLIENTS, ALPHA = 20, 0.3
EPOCHS, BATCH = 5, 32
LRS = (1e-3, 3e-3)
ROUNDS = (20, 50, 100, 200)
WEIGHTS = (0.25, 0.5, 0.75)
TRAINED = ("FED-ZERO", "FED-COT", "LOCAL-COT", "CEN-COT", "SUP")
FUSED = {"FUSE-FED": "FED-COT", "FUSE-LOCAL": "LOCAL-COT", "FUSE-ZERO": "FED-ZERO"}
FUSE_LLM = {"FUSE-FED": "COT128", "FUSE-LOCAL": "COT128", "FUSE-ZERO": "ZERO"}
HASHED = ("scripts/distill.py", "scripts/distill_report.py", "scripts/control_two_call.py",
          "scripts/control_two_call_report.py", "DISTILL_PLAN.md")


# ------------------------------------------------------------------ small helpers
def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf8") as f:
        f.write(line + "\n")


def file_sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def save_npz(path, **arrays):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def fuse(p_slm, p_llm, w):
    """slm^w * llm^(1-w), rows normalised. Broadcasts over leading axes."""
    p = (np.clip(np.asarray(p_slm, np.float64), 1e-30, None) ** w
         * np.clip(np.asarray(p_llm, np.float64), 1e-30, None) ** (1 - w))
    return p / p.sum(axis=-1, keepdims=True)


# ------------------------------------------------------------------ tables
def build_k_tables():
    """lt_k1 / lt_k2: long-tailed tables from merchant groups no earlier table has used."""
    t = D._clean_d2()
    t["group"] = [D.normalize(x, drop_digit_tokens=True) for x in t["text"]]
    n_labels = t.groupby("group")["label"].nunique()
    ambiguous = set(n_labels[n_labels > 1].index)
    used = set()
    for name in ("d2", "lt_dev", "lt_j1", "lt_j2"):
        used |= set(D.load_table(name)["group"])
    t = t[(t["label"] != D.LT_DROP_CLASS) & ~t["group"].isin(ambiguous | used)].reset_index(drop=True)
    classes = sorted(t["label"].unique())
    split = np.random.default_rng(SPLIT_SEED)
    half = {"lt_k1": [], "lt_k2": []}
    for c in classes:
        g = split.permutation(np.sort(t.loc[t["label"] == c, "group"].unique()))
        half["lt_k1"].extend(g[:len(g) // 2])
        half["lt_k2"].extend(g[len(g) // 2:])
    out = {}
    for name in JUDGE:
        mine = t[t["group"].isin(set(half[name]))]
        rng = np.random.default_rng(K_SEEDS[name])
        keep = []
        for c, size in zip(rng.permutation(classes), D.lt_sizes(len(classes))):
            idx = mine.index[mine["label"] == c].to_numpy()
            keep.extend(rng.choice(idx, size=min(size, len(idx)), replace=False))
        s = mine.loc[sorted(keep), ["text", "label", "group"]].reset_index(drop=True)
        s["amount"], s["direction"], s["location"], s["account"] = 0.0, 0.0, "", ""
        out[name] = s[["text", "label", "amount", "direction", "location", "account", "group"]]
    return out


def check_disjoint(tables):
    """No merchant group shared between lt_k1, lt_k2 and any earlier table."""
    old = {n: set(D.load_table(n)["group"]) for n in ("d2", "lt_dev", "lt_j1", "lt_j2")}
    new = {n: set(tables[n]["group"]) for n in JUDGE}
    for n in JUDGE:
        for m in old:
            assert not new[n] & old[m], f"{n} shares groups with {m}"
    assert not new["lt_k1"] & new["lt_k2"], "lt_k1 and lt_k2 share groups"


def write_tables():
    tables = build_k_tables()
    check_disjoint(tables)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        assert len(t["label"].unique()) == 15 and "Mortgage" not in set(t["label"])
        path = OUT / "tables" / f"{name}.csv"
        text = t.to_csv(index=False, lineterminator="\n")
        if path.exists():
            assert path.read_bytes() == text.encode("utf8"), f"{name} differs from the stored table"
        else:
            path.write_bytes(text.encode("utf8"))
        log(f"table {name}: {len(t)} rows, {t['group'].nunique()} groups, zero group overlap")


def load_table(name):
    """-> classes, y, texts, groups (object arrays)."""
    if name == DEV:
        t = D.load_table(DEV)
    else:
        t = pd.read_csv(OUT / "tables" / f"{name}.csv", keep_default_na=False)
    classes = tuple(sorted(t["label"].unique()))
    y = t["label"].map({c: i for i, c in enumerate(classes)}).to_numpy(np.int64)
    return classes, y, t["text"].astype(str).to_numpy(object), t["group"].astype(str).to_numpy(object)


# ------------------------------------------------------------------ folds and clients
def make_folds(y, groups, seed, k=N_FOLDS):
    """Fold number per row. Whole merchant groups, balanced inside each class: groups of a
    class are permuted and each goes to the fold with fewest rows of that class (ties: fewest
    rows overall, then lowest fold number)."""
    rng = np.random.default_rng(seed)
    y, groups = np.asarray(y), np.asarray(groups).astype(str)
    rows = {}
    for i, g in enumerate(groups):
        rows.setdefault(g, []).append(i)
    fold = np.full(len(y), -1, dtype=np.int64)
    total = np.zeros(k, dtype=np.int64)
    for c in np.unique(y):
        mine = np.zeros(k, dtype=np.int64)
        for g in rng.permutation(np.unique(groups[y == c])):
            j = min(range(k), key=lambda i: (mine[i], total[i], i))
            fold[rows[g]] = j
            mine[j] += len(rows[g])
            total[j] += len(rows[g])
    assert (fold >= 0).all() and (total > 0).all()
    return fold


def client_seed(fold, rep):
    return 5300 + 10 * fold + rep


# ------------------------------------------------------------------ training
def fed_train(X, y_fit, parts, X_test, n_classes, *, seed, lr, snapshots, ids_k=None):
    """The fedavg / no-note / no-GMM loop of methods.run_method, with test predictions taken
    after the rounds in `snapshots`. `y_fit` are the training labels of the method (pseudo
    labels, or true labels for SUP only). ids_k: client numbers for the local_train seed."""
    ids_k = range(len(parts)) if ids_k is None else ids_k
    X = torch.from_numpy(X)
    y = torch.from_numpy(np.asarray(y_fit)).long()
    Xt = torch.from_numpy(X_test)
    model = fl.make_model(n_classes, seed, "cpu")
    counts = np.asarray([len(p) for p in parts])
    index = [torch.from_numpy(np.asarray(p)) for p in parts]
    out = {}
    for rnd in range(1, max(snapshots) + 1):
        states = []
        for k, ix in zip(ids_k, index):
            local = copy.deepcopy(model)
            fl.local_train(local, X[ix], y[ix], seed=stable_seed("train", seed, rnd, k),
                           lr=lr, epochs=EPOCHS, batch=BATCH)
            states.append({n: v.detach().clone() for n, v in local.state_dict().items()})
        coef, _ = fl.bounded_coefficients(counts, np.ones(len(parts)))
        model.load_state_dict(fl.weighted_average(states, coef))
        if rnd in snapshots:
            out[rnd] = fl.predict_proba(model, Xt).numpy().astype(np.float64)
    return out


def train_method(method, X, y_fit, parts, X_test, n_classes, *, seed, lr, snapshots):
    """{round: probs (n_test, C)}; LOCAL-COT: {round: (n_clients, n_test, C)}."""
    kw = dict(seed=seed, lr=lr, snapshots=snapshots)
    if method == "LOCAL-COT":
        each = [fed_train(X, y_fit, [p], X_test, n_classes, ids_k=[k], **kw)
                for k, p in enumerate(parts)]
        return {r: np.stack([e[r] for e in each]) for r in snapshots}
    if method == "CEN-COT":
        parts = [np.arange(len(X))]
    return fed_train(X, y_fit, parts, X_test, n_classes, **kw)


def init_worker():
    from threadpoolctl import threadpool_limits
    global _LIMITS
    _LIMITS = threadpool_limits(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)


def run_job(job):
    t0 = time.time()
    out = train_method(job["method"], job["X"], job["y_fit"], job["parts"], job["X_test"],
                       job["C"], seed=job["seed"], lr=job["lr"], snapshots=job["snapshots"])
    save_npz(job["path"], idx=job["idx"],
             **{f"probs{r}": p.astype(np.float32) for r, p in out.items()})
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
        with mp.get_context("spawn").Pool(workers, initializer=init_worker) as pool:
            for n, (path, sec) in enumerate(pool.imap_unordered(run_job, todo), 1):
                log(f"  [{n}/{len(todo)}] {pathlib.Path(path).name} {sec:.0f} s")
    log(f"training done in {time.time() - t0:.0f} s")


def labels_for(method, llm_probs, y_true):
    """Training labels of a method. Pseudo-label methods never receive y_true."""
    if method == "SUP":
        return np.asarray(y_true).copy()
    return llm_probs["ZERO" if method == "FED-ZERO" else "COT128"].argmax(1)


def table_jobs(name, encoder, llm_probs, reps, settings, where):
    """settings: method -> list of (lr, snapshots)."""
    classes, y, texts, groups = load_table(name)
    fold = make_folds(y, groups, FOLD_SEEDS[name])
    X = fl.build_features(encoder(list(texts)), np.zeros(len(y)), np.zeros(len(y)))
    jobs = []
    for f in range(N_FOLDS):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        assert not set(groups[tr]) & set(groups[te])
        oracle = Oracle(y[tr], y[te], groups[te].astype(str))     # client simulation and SUP
        labels = {m: labels_for(m, {k: v[tr] for k, v in llm_probs.items()},
                                oracle.train_labels_for_sup()) for m in settings}
        for r in reps:
            parts = oracle.dirichlet_partition(N_CLIENTS, ALPHA, client_seed(f, r))
            for m, runs in settings.items():
                for lr, snaps in runs:
                    jobs.append(dict(method=m, X=X[tr], y_fit=labels[m], parts=parts, X_test=X[te],
                                     C=len(classes), seed=client_seed(f, r), lr=lr,
                                     snapshots=tuple(snaps), idx=te,
                                     path=str(where(m, lr, f, r))))
    return jobs


def dev_path(method, lr, f, r):
    return OUT / "preds" / f"dev_{method}_lr{lr:g}_f{f}_r{r}.npz"


def judge_path(name, method, f, r):
    return OUT / "preds" / f"judge_{name}_{method}_f{f}_r{r}.npz"


def assemble(paths, key, n, n_classes):
    """Out-of-fold probabilities of all folds; every row must be tested exactly once."""
    full, seen = None, np.zeros(n, dtype=np.int64)
    for path in paths:
        z = np.load(path)
        p, idx = z[key], z["idx"]
        if full is None:
            full = np.full(p.shape[:-2] + (n, n_classes), np.nan)
        full[..., idx, :] = p
        seen[idx] += 1
    assert (seen == 1).all() and np.isfinite(full).all()
    return full


def macro_f1(y, probs, n_classes):
    """Macro-F1 of pooled predictions; with a leading client axis, the mean over clients."""
    preds = np.asarray(probs).argmax(-1).reshape(-1, len(y))
    return float(np.mean([CR.scores(y, p, n_classes)[0] for p in preds]))


# ------------------------------------------------------------------ development and freezing
def pick_setting(rows):
    """rows: dicts with lr, rounds, f1. Best F1; ties: fewer rounds, then smaller lr."""
    return min(rows, key=lambda r: (-round(r["f1"], 12), r["rounds"], r["lr"]))


def pick_weight(rows):
    """rows: dicts with w, f1. Best F1; ties: 0.5, then smaller w."""
    return min(rows, key=lambda r: (-round(r["f1"], 12), r["w"] != 0.5, r["w"]))


def select_on_dev(llm_probs):
    classes, y, _, _ = load_table(DEV)
    n, K = len(y), len(classes)
    scores, chosen, probs = [], {}, {}
    for m in TRAINED:
        rows = []
        for lr in LRS:
            paths = [dev_path(m, lr, f, 0) for f in range(N_FOLDS)]
            for rounds in ROUNDS:
                p = assemble(paths, f"probs{rounds}", n, K)
                rows.append(dict(method=m, lr=lr, rounds=rounds, f1=macro_f1(y, p, K)))
        scores += rows
        best = pick_setting(rows)
        chosen[m] = {"lr": best["lr"], "rounds": best["rounds"]}
        probs[m] = assemble([dev_path(m, best["lr"], f, 0) for f in range(N_FOLDS)],
                            f"probs{best['rounds']}", n, K)
    fuse_scores, weights = [], {}
    for m, base in FUSED.items():
        rows = [dict(method=m, w=w, f1=macro_f1(y, fuse(probs[base], llm_probs[FUSE_LLM[m]], w), K))
                for w in WEIGHTS]
        fuse_scores += rows
        weights[m] = pick_weight(rows)["w"]
    reference = {f"LLM-{k}": macro_f1(y, llm_probs[v], K)
                 for k, v in (("ZERO", "ZERO"), ("COT", "COT128"))}
    return dict(selected=chosen, weights=weights, dev_scores=scores, dev_fuse_scores=fuse_scores,
                dev_llm_f1=reference)


def current_hashes():
    h = {f: file_sha(ROOT / f) for f in HASHED}
    h["src"] = C.check_sha()
    for n in JUDGE:
        h[f"tables/{n}.csv"] = file_sha(OUT / "tables" / f"{n}.csv")
    return h


def freeze(result):
    path = OUT / "selected.json"
    assert not path.exists()
    result = dict(result, hashes=current_hashes(), frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    path.write_text(json.dumps(result, indent=2), encoding="utf8")
    (OUT / "selected.sha256").write_text(file_sha(path), encoding="utf8")
    log(f"selected.json frozen: {result['selected']} weights {result['weights']}")


def verify_frozen():
    path = OUT / "selected.json"
    assert file_sha(path) == (OUT / "selected.sha256").read_text(encoding="utf8"), "selected.json changed"
    s = json.loads(path.read_text(encoding="utf8"))
    now = current_hashes()
    assert now == s["hashes"], f"files changed after freezing: " \
        f"{[k for k in now if now[k] != s['hashes'].get(k)]}"
    return s


# ------------------------------------------------------------------ LLM stage
def llm_path(name, method):
    return OUT / "llm" / f"{name}_{method}.npz"


def llm_stage(names):
    todo = [(n, m) for n in names for m in ("ZERO", "COT128") if not llm_path(n, m).exists()]
    if not todo:
        return
    from src.llm import LLM
    C.OUT, C.log = OUT, log             # guarded() logs into results_distill
    llm = LLM("qwen3")
    for name, m in todo:
        classes, _, texts, groups = load_table(name)
        log(f"LLM {name} {m}: start ({len(texts)} rows, {len(classes)} classes)")
        t0 = time.time()
        out = C.Runner(llm, classes, texts, groups).run(m)
        save_npz(llm_path(name, m), **out)
        log(f"LLM {name} {m}: done in {time.time() - t0:.0f} s")
    log(f"newly generated: {llm.generated}")
    llm.unload()


def llm_probs_of(name):
    return {m: np.load(llm_path(name, m))["probs"].astype(np.float64) for m in ("ZERO", "COT128")}


# ------------------------------------------------------------------ timing
class NullCache:
    def get(self, keys):
        return {}

    def put(self, items):
        pass


def timing(n=240, batch=24):
    """Seconds per transaction on this machine, caches bypassed, model loading excluded."""
    path = OUT / "timing.json"
    if path.exists():
        return
    from src.llm import LLM, Encoder, label_prompt
    C.OUT, C.log = OUT, log
    classes, _, texts, _ = load_table("lt_k1")
    idx = np.linspace(0, len(texts) - 1, n).astype(int)
    assert len(set(idx)) == n
    sample = [str(texts[i]) for i in idx]
    warm = [str(texts[i]) for i in np.setdiff1d(np.arange(len(texts)), idx)[:batch]]
    C.wait_for_gpu()
    llm = LLM("qwen3", batch_size=batch)
    llm.cache = NullCache()

    def llm_cot(items):
        out = C.gen128(llm, [C.cot128_prompt(classes, t) for t in items])
        llm.label_probs([label_prompt(classes, C.augmented("COT128", t, o), 0, 0)
                         for t, o in zip(items, out)], len(classes))

    llm._load()
    llm_cot(warm)
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(0, n, batch):
        llm_cot(sample[i:i + batch])
    torch.cuda.synchronize()
    llm_sec = time.time() - t0
    llm.unload()

    enc = Encoder(device="cuda")
    enc.cache = NullCache()
    model = fl.make_model(len(classes), 0, "cuda")

    def slm(items):
        x = fl.build_features(enc(items), np.zeros(len(items)), np.zeros(len(items)))
        fl.predict_proba(model, torch.from_numpy(x).to("cuda")).cpu().numpy()

    slm(warm)
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(0, n, batch):
        slm(sample[i:i + batch])
    torch.cuda.synchronize()
    slm_sec = time.time() - t0
    path.write_text(json.dumps(dict(n=n, batch=batch, device=torch.cuda.get_device_name(0),
                                    llm_cot_ms=1000 * llm_sec / n, slm_ms=1000 * slm_sec / n),
                               indent=2), encoding="utf8")
    log(f"timing: LLM-COT {1000 * llm_sec / n:.1f} ms, small model {1000 * slm_sec / n:.3f} ms per row")


# ------------------------------------------------------------------ pipeline
def pipeline(workers, *, llm_fn=llm_stage, encoder=None, timing_fn=timing):
    if encoder is None:
        from src.llm import Encoder
        encoder = Encoder()
    write_tables()
    if not (OUT / "selected.json").exists():
        assert not list((OUT / "llm").glob("lt_k*")), "lt_k was run before freezing"
        llm_fn([DEV])
        jobs = table_jobs(DEV, encoder, llm_probs_of(DEV), (0,),
                          {m: [(lr, ROUNDS) for lr in LRS] for m in TRAINED}, dev_path)
        run_jobs(jobs, workers)
        freeze(select_on_dev(llm_probs_of(DEV)))
    s = verify_frozen()
    llm_fn(list(JUDGE))
    jobs = []
    for name in JUDGE:
        settings = {m: [(v["lr"], (v["rounds"],))] for m, v in s["selected"].items()}
        jobs += table_jobs(name, encoder, llm_probs_of(name), REPS, settings,
                           lambda m, lr, f, r, name=name: judge_path(name, m, f, r))
    run_jobs(jobs, workers)
    verify_frozen()
    timing_fn()
    verify_frozen()
    log("ALL DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    log(f"start, src sha {C.check_sha()}, pid {os.getpid()}")
    pipeline(args.workers)
    C.check_sha()


if __name__ == "__main__":
    main()
