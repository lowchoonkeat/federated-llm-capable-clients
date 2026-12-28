"""PARTIAL_PLAN.md (frozen): only some clients can run the LLM. Resumable.

Order: build lt_p1/lt_p2 -> LLM on lt_dev (qwen3 COT128 labels, EMB-ZS (c) examples) ->
development grid on lt_dev -> freeze selected.json -> LLM on lt_p1/lt_p2 -> EMB-ZS and judging
training runs -> re-check hashes. Scoring of the judging runs is done only by partial_report.py.
Everything is written under results_partial/; distill.py's own log/load_table are never used.
True labels are used here for: folds, the Dirichlet client split, SUP-S, and scoring the
development grid.
Usage: python scripts/partial.py [--workers 6]
"""
import argparse
import copy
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
import distill as X
from src import data as D
from src import fl
from src.llm import class_help
from src.methods import stable_seed
from src.oracle import Oracle

OUT = ROOT / "results_partial"
DISTILL_TABLES = ROOT / "results_distill" / "tables"      # read only
PLAN_SHA = "fc38ae06df022486aecf9576d70011545a5446a866a9f910aba7836a37519761"
DEV = "lt_dev"
JUDGE = ("lt_p1", "lt_p2")
TABLE_NO = {"lt_dev": 0, "lt_p1": 1, "lt_p2": 2}
FOLD_SEEDS = {"lt_dev": 5202, "lt_p1": 7200, "lt_p2": 7201}
SPLIT_SEED = 7026
P_SEEDS = {"lt_p1": 7100, "lt_p2": 7101}
P_ROWS = {"lt_p1": 1999, "lt_p2": 1847}        # trial count stated in the plan
DROP = ("Fees", "Mortgage", "Rent")
OLD_TABLES = ("d2", "lt_dev", "lt_j1", "lt_j2", "lt_k1", "lt_k2")
S_SEED, CLIENT_SEED = 7400, 7300
N_FOLDS, REPS = 5, (0, 1, 2, 3, 4)
N_CLIENTS, ALPHA = 20, 0.3
MAIN_M = 4
FED_MS, SEMI_MS, LOCAL_MS = (20, 10, 4, 2), (10, 4, 2), (10, 4, 2)
LRS = (1e-3, 3e-3)
ROUNDS = (20, 50, 100, 200)
SEMI_ROUNDS = (50, 100, 200)
TAUS = (0.7, 0.9)
WARMUP, LOG_EVERY = 20, 10
EMB_VARIANTS = ("a", "b", "c")
EXAMPLE_TOKENS = 768
EXAMPLE_PROMPT = ('List 30 different example bank transaction descriptions for the category "{}". '
                  "One per line, no numbering.")
HASHED = ("PARTIAL_PLAN.md", "scripts/partial.py", "scripts/partial_report.py",
          "scripts/distill.py", "scripts/distill_report.py", "scripts/control_two_call.py",
          "scripts/control_two_call_report.py")


def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf8") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------ tables
def old_groups():
    out = {}
    for name in OLD_TABLES:
        if name in ("lt_k1", "lt_k2"):
            t = pd.read_csv(DISTILL_TABLES / f"{name}.csv", keep_default_na=False)
        else:
            t = D.load_table(name)
        out[name] = set(t["group"].astype(str))
    return out


def build_p_tables():
    """lt_p1 / lt_p2: long-tailed tables from merchant groups no earlier table has used."""
    t = D._clean_d2()
    t["group"] = [D.normalize(x, drop_digit_tokens=True) for x in t["text"]]
    n_labels = t.groupby("group")["label"].nunique()
    ambiguous = set(n_labels[n_labels > 1].index)
    used = set().union(*old_groups().values())
    t = t[~t["label"].isin(DROP) & ~t["group"].isin(ambiguous | used)].reset_index(drop=True)
    classes = sorted(t["label"].unique())
    split = np.random.default_rng(SPLIT_SEED)
    half = {n: [] for n in JUDGE}
    for c in classes:
        g = split.permutation(np.sort(t.loc[t["label"] == c, "group"].unique()))
        half["lt_p1"].extend(g[:len(g) // 2])
        half["lt_p2"].extend(g[len(g) // 2:])
    out = {}
    for name in JUDGE:
        mine = t[t["group"].isin(set(half[name]))]
        rng = np.random.default_rng(P_SEEDS[name])
        keep = []
        for c, size in zip(rng.permutation(classes), D.lt_sizes(len(classes))):
            idx = mine.index[mine["label"] == c].to_numpy()
            keep.extend(rng.choice(idx, size=min(size, len(idx)), replace=False))
        s = mine.loc[sorted(keep), ["text", "label", "group"]].reset_index(drop=True)
        s["amount"], s["direction"], s["location"], s["account"] = 0.0, 0.0, "", ""
        out[name] = s[["text", "label", "amount", "direction", "location", "account", "group"]]
    return out


def check_disjoint(tables):
    """No merchant group shared between lt_p1, lt_p2 and any earlier table."""
    old = old_groups()
    new = {n: set(tables[n]["group"]) for n in JUDGE}
    for n in JUDGE:
        for m in old:
            assert not new[n] & old[m], f"{n} shares groups with {m}"
    assert not new["lt_p1"] & new["lt_p2"], "lt_p1 and lt_p2 share groups"


def write_tables():
    tables = build_p_tables()
    check_disjoint(tables)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        assert t["label"].nunique() == 14 and not set(DROP) & set(t["label"])
        assert len(t) == P_ROWS[name], f"{name} has {len(t)} rows, the plan says {P_ROWS[name]}"
        path = OUT / "tables" / f"{name}.csv"
        data = t.to_csv(index=False, lineterminator="\n").encode("utf8")
        if path.exists():
            assert path.read_bytes() == data, f"{name} differs from the stored table"
        else:
            path.write_bytes(data)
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


# ------------------------------------------------------------------ clients
def draw_s(name, fold, rep, m):
    """Numbers of the m capable clients (sorted). Nested over m, independent of the data."""
    rng = np.random.default_rng([S_SEED, TABLE_NO[name], fold, rep])
    return np.sort(rng.permutation(N_CLIENTS)[:m])


def client_seed(fold, rep):
    return CLIENT_SEED + 10 * fold + rep


def split_of(y, groups, folds, fold, rep):
    """-> train rows, test rows, client index arrays (into the train rows). Clients have at
    least 5 samples (Oracle.dirichlet_partition tops small ones up), so none is empty."""
    tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    assert not set(groups[tr]) & set(groups[te])
    oracle = Oracle(y[tr], y[te], groups[te].astype(str))
    return tr, te, oracle.dirichlet_partition(N_CLIENTS, ALPHA, client_seed(fold, rep)), oracle


# ------------------------------------------------------------------ training
def fed_on(clients, X_test, n_classes, *, seed, lr, snapshots):
    """distill.fed_train over the clients given as (client number, features, labels) and no one
    else. Sample-count weights; the local_train seed uses the original client number."""
    Xc = np.concatenate([c[1] for c in clients])
    yc = np.concatenate([c[2] for c in clients])
    cuts = np.cumsum([0] + [len(c[1]) for c in clients])
    parts = [np.arange(a, b) for a, b in zip(cuts[:-1], cuts[1:])]
    return X.fed_train(Xc, yc, parts, X_test, n_classes, seed=seed, lr=lr, snapshots=snapshots,
                       ids_k=[c[0] for c in clients])


def semi_coefficients(s_counts, u_counts):
    """Aggregation weights, S first. If U's total weight exceeds S's, U is scaled down to it."""
    s, u = np.asarray(s_counts, np.float64), np.asarray(u_counts, np.float64)
    if len(u) and u.sum() > s.sum():
        u = u * (s.sum() / u.sum())
    w = np.concatenate([s, u])
    return w / w.sum()


def train_semi(labelled, unlabelled, X_test, n_classes, *, seed, lr, tau, snapshots,
               warmup=WARMUP, log_every=LOG_EVERY):
    """FED-SEMI. labelled: (client, features, labels); unlabelled: (client, features) only --
    this function cannot receive any label of an unlabelled client. -> {round: probs}, record."""
    labelled = [(k, torch.from_numpy(x), torch.from_numpy(np.asarray(y)).long())
                for k, x, y in labelled]
    unlabelled = [(k, torch.from_numpy(x)) for k, x in unlabelled]
    Xt = torch.from_numpy(X_test)
    model = fl.make_model(n_classes, seed, "cpu")

    def one(k, rnd, x, y):
        local = copy.deepcopy(model)
        fl.local_train(local, x, y, seed=stable_seed("train", seed, rnd, k), lr=lr,
                       epochs=X.EPOCHS, batch=X.BATCH)
        return {n: v.detach().clone() for n, v in local.state_dict().items()}

    out, kept, rounds, keeps, labels = {}, [], [], [], []
    for rnd in range(1, max(snapshots) + 1):
        states = [one(k, rnd, x, y) for k, x, y in labelled]
        u_counts = []
        if rnd > warmup:
            masks, preds, n_kept = [], [], []
            for k, x in unlabelled:
                conf, lab = fl.predict_proba(model, x).max(1)   # the received global model
                mask, lab = (conf >= tau).clone(), lab.clone()
                n = int(mask.sum())
                if n:       # a client with nothing kept skips the round
                    states.append(one(k, rnd, x[mask], lab[mask]))
                    u_counts.append(n)
                masks.append(mask.numpy())
                preds.append(lab.numpy())
                n_kept.append(n)
            kept.append(n_kept)
            if rnd % log_every == 0:
                rounds.append(rnd)
                keeps.append(np.concatenate(masks))
                labels.append(np.concatenate(preds))
        coef = semi_coefficients([len(x) for _, x, _ in labelled], u_counts)
        model.load_state_dict(fl.weighted_average(states, coef))
        if rnd in snapshots:
            out[rnd] = fl.predict_proba(model, Xt).numpy().astype(np.float64)
    n_u = sum(len(x) for _, x in unlabelled)
    record = dict(
        semi_kept=np.asarray(kept, np.int32).reshape(len(kept), len(unlabelled)),
        semi_rounds=np.asarray(rounds, np.int64),
        semi_keep=np.asarray(keeps, bool).reshape(len(rounds), n_u),
        semi_label=np.asarray(labels, np.int16).reshape(len(rounds), n_u))
    return out, record


def cell_jobs(*, method, m, Xtr, parts, S, cot=None, truth=None, small=None, rows=None,
              blocks=None):
    """Data handed to one training run. Only the labels the method may use are copied into it.
    cot / truth / small: labels over the train rows; rows: table row numbers of the train rows;
    blocks: Xtr[parts[k]] per client, passed to share the arrays between the runs of a cell."""
    S = [int(k) for k in S]
    U = [k for k in range(len(parts)) if k not in S]

    if blocks is None:
        blocks = [Xtr[p] for p in parts]

    def data(ids, labels):
        return [(k, blocks[k], np.asarray(labels)[parts[k]].copy()) for k in ids]

    if method in ("FED-S", "LOCAL-S"):
        return dict(kind="local" if method == "LOCAL-S" else "fed", clients=data(S, cot))
    if method == "CEN-S":
        idx = np.sort(np.concatenate([parts[k] for k in S]))
        return dict(kind="fed", clients=[(0, Xtr[idx], np.asarray(cot)[idx].copy())])
    if method == "SUP-S":
        return dict(kind="fed", clients=data(S, truth))
    if method == "FED-MIX":
        clients = data(S, cot) + data(U, small)
        return dict(kind="fed", clients=sorted(clients, key=lambda c: c[0]))
    assert method == "FED-SEMI" and U
    job = dict(kind="semi", clients=data(S, cot), unlabelled=[(k, blocks[k]) for k in U])
    if rows is not None:        # only stored next to the record, for scoring afterwards
        job["meta"] = dict(u_client=np.asarray(U, np.int64),
                           u_size=np.asarray([len(parts[k]) for k in U], np.int64),
                           semi_row=np.concatenate([np.asarray(rows)[parts[k]] for k in U]))
    return job


def run_job(job):
    t0 = time.time()
    kw = dict(seed=job["seed"], lr=job["lr"], snapshots=job["snapshots"])
    extra = dict(job.get("meta", {}))
    Xt, K = job["X_test"], job["C"]
    if job["kind"] == "semi":
        out, record = train_semi(job["clients"], job["unlabelled"], Xt, K, tau=job["tau"],
                                 warmup=job["warmup"], log_every=job["log_every"], **kw)
        extra.update(record)
    elif job["kind"] == "local":
        each = [fed_on([c], Xt, K, **kw) for c in job["clients"]]
        out = {r: np.stack([e[r] for e in each]) for r in job["snapshots"]}
    else:
        out = fed_on(job["clients"], Xt, K, **kw)
    X.save_npz(job["path"], idx=job["idx"],
               client=np.asarray([c[0] for c in job["clients"]], np.int64),
               **{f"probs{r}": p.astype(np.float32) for r, p in out.items()}, **extra)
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


def features(name, encoder):
    classes, y, texts, groups = load_table(name)
    Xf = fl.build_features(encoder(list(texts)), np.zeros(len(y)), np.zeros(len(y)))
    return classes, y, groups, Xf


def table_jobs(name, encoder, cot, runs, reps, where, small=None):
    """runs: (method, m, lr, tau, snapshots); cot / small: pseudo labels of the whole table."""
    classes, y, groups, Xf = features(name, encoder)
    folds = X.make_folds(y, groups, FOLD_SEEDS[name])
    jobs = []
    for f in range(N_FOLDS):
        for r in reps:
            tr, te, parts, oracle = split_of(y, groups, folds, f, r)
            truth = oracle.train_labels_for_sup()
            Xtr, Xte = Xf[tr], Xf[te]
            blocks = [Xtr[p] for p in parts]
            for method, m, lr, tau, snaps in runs:
                job = cell_jobs(method=method, m=m, Xtr=Xtr, parts=parts, blocks=blocks,
                                S=draw_s(name, f, r, m), cot=cot[tr], truth=truth,
                                small=None if small is None else small[tr], rows=tr)
                job.update(X_test=Xte, C=len(classes), seed=client_seed(f, r), lr=lr, tau=tau,
                           snapshots=tuple(snaps), warmup=WARMUP, log_every=LOG_EVERY, idx=te,
                           path=str(where(method, m, lr, tau, f, r)))
                jobs.append(job)
    return jobs


def dev_path(method, lr, tau, f):
    return OUT / "preds" / f"dev_{method}_lr{lr:g}_tau{tau:g}_f{f}.npz"


def judge_path(name, method, m, f, r):
    return OUT / "preds" / f"judge_{name}_{method}_m{m}_f{f}_r{r}.npz"


def dev_runs():
    """All grid runs (m = 4); tau is 0 where it does not apply."""
    runs = [(m, MAIN_M, lr, 0.0, ROUNDS) for m in ("FED-S", "LOCAL-S", "CEN-S") for lr in LRS]
    runs += [("FED-SEMI", MAIN_M, lr, tau, SEMI_ROUNDS) for lr in LRS for tau in TAUS]
    return runs


def judge_runs(selected):
    """The judging runs of one (table, fold, repetition). LOCAL-S is trained once, for the
    largest m: the single models of the smaller, nested S are the same ones."""
    def one(method, m, setting):
        s = selected[setting]
        return (method, m, s["lr"], s.get("tau", 0.0), (s["rounds"],))

    runs = [one("FED-S", m, "FED-S") for m in FED_MS]
    runs += [one("LOCAL-S", max(LOCAL_MS), "LOCAL-S")]
    runs += [one("FED-SEMI", m, "FED-SEMI") for m in SEMI_MS]
    runs += [one("CEN-S", MAIN_M, "CEN-S"), one("FED-MIX", MAIN_M, "FED-S"),
             one("SUP-S", MAIN_M, "FED-S")]
    return runs


# ------------------------------------------------------------------ EMB-ZS
def class_vectors(variant, classes, encoder, examples=None):
    """One unit vector per class, from the class names (and the server-side examples) only."""
    if variant == "a":
        v = np.asarray(encoder(list(classes)), np.float64)
    elif variant == "b":
        v = np.asarray(encoder([f"{c}: {class_help(c)}" for c in classes]), np.float64)
    else:
        assert variant == "c"
        v = np.stack([np.asarray(encoder(list(examples[c])), np.float64).mean(0) for c in classes])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def cosine(text_emb, vectors):
    t = np.asarray(text_emb, np.float64)
    return t / np.linalg.norm(t, axis=1, keepdims=True) @ vectors.T


def emb_zs(name, encoder, examples):
    """variant -> cosine similarities (n, C) of every row of a table."""
    classes, _, texts, _ = load_table(name)
    emb = encoder(list(texts))
    return {v: cosine(emb, class_vectors(v, classes, encoder, examples)) for v in EMB_VARIANTS}


def load_examples():
    return json.loads((OUT / "llm" / "examples.json").read_text(encoding="utf8"))


def example_lines(output):
    return [s.strip() for s in output.split("\n") if s.strip()]


# ------------------------------------------------------------------ LLM stages
def llm_path(name, method):
    return OUT / "llm" / f"{name}_{method}.npz"


def labels_of(name, method):
    return np.load(llm_path(name, method))["probs"].argmax(1)


def run_labels(llm, name, key, method):
    classes, _, texts, groups = load_table(name)
    log(f"LLM {llm.key} {name} {key}: start ({len(texts)} rows, {len(classes)} classes)")
    t0 = time.time()
    out = C.Runner(llm, classes, texts, groups).run(method)
    X.save_npz(llm_path(name, key), **out)
    log(f"LLM {llm.key} {name} {key}: done in {time.time() - t0:.0f} s")


def gen_examples(llm, classes):
    """class -> example descriptions; one greedy call per class, lines that are not empty."""
    def compute(batch):
        with torch.inference_mode():
            inp = llm._encode(batch)
            out = llm.model.generate(**inp, max_new_tokens=EXAMPLE_TOKENS, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     pad_token_id=llm.tok.pad_token_id)
        texts = llm.tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return [t.strip() for t in texts]

    prompts = [EXAMPLE_PROMPT.format(c) for c in classes]
    outputs = C.guarded(llm, lambda p: llm._run(f"note:{EXAMPLE_TOKENS}", list(p), compute),
                        f"note:{EXAMPLE_TOKENS}", prompts)
    return {c: example_lines(o) for c, o in zip(classes, outputs)}


def llm_dev():
    """qwen3: COT128 labels of lt_dev and the EMB-ZS (c) examples."""
    path = OUT / "llm" / "examples.json"
    if llm_path(DEV, "COT128").exists() and path.exists():
        return
    from src.llm import LLM
    C.OUT, C.log = OUT, log             # guarded() logs into results_partial
    llm = LLM("qwen3")
    if not llm_path(DEV, "COT128").exists():
        run_labels(llm, DEV, "COT128", "COT128")
    if not path.exists():
        examples = gen_examples(llm, load_table(DEV)[0])
        assert all(examples.values()), "a class has no example line"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(examples, indent=1), encoding="utf8")
        os.replace(tmp, path)
        log("EMB-ZS examples: " + ", ".join(f"{c} {len(v)}" for c, v in examples.items()))
    log(f"newly generated: {llm.generated}")
    llm.unload()


def llm_judge():
    """qwen3 ZERO and COT128, then qwen25 ZERO (stored as SMALL), on lt_p1 / lt_p2."""
    plan = (("qwen3", (("ZERO", "ZERO"), ("COT128", "COT128"))), ("qwen25", (("SMALL", "ZERO"),)))
    for model, outputs in plan:
        todo = [(n, key, m) for n in JUDGE for key, m in outputs if not llm_path(n, key).exists()]
        if not todo:
            continue
        from src.llm import LLM
        C.OUT, C.log = OUT, log
        llm = LLM(model)
        for name, key, m in todo:
            run_labels(llm, name, key, m)
        log(f"newly generated: {llm.generated}")
        llm.unload()


# ------------------------------------------------------------------ development and freezing
def pick_setting(rows):
    """rows: dicts with lr, rounds, tau, f1. Best F1; ties: fewer rounds, then smaller lr,
    then larger tau."""
    return min(rows, key=lambda r: (-round(r["f1"], 12), r["rounds"], r["lr"], -r.get("tau", 0.0)))


def pick_variant(rows):
    """rows: dicts with variant, f1. Best F1; ties: (a), (b), (c)."""
    return min(rows, key=lambda r: (-round(r["f1"], 12), EMB_VARIANTS.index(r["variant"])))


def select_on_dev(encoder):
    classes, y, _, _ = load_table(DEV)
    n, K = len(y), len(classes)
    scores = []
    for method, _, lr, tau, snaps in dev_runs():
        paths = [dev_path(method, lr, tau, f) for f in range(N_FOLDS)]
        for rounds in snaps:
            p = X.assemble(paths, f"probs{rounds}", n, K)
            scores.append(dict(method=method, lr=lr, tau=tau, rounds=rounds,
                               f1=X.macro_f1(y, p, K)))
    chosen = {}
    for method in ("FED-S", "LOCAL-S", "CEN-S", "FED-SEMI"):
        best = pick_setting([r for r in scores if r["method"] == method])
        chosen[method] = {"lr": best["lr"], "rounds": best["rounds"]}
        if method == "FED-SEMI":
            chosen[method]["tau"] = best["tau"]
    sims = emb_zs(DEV, encoder, load_examples())
    emb = [dict(variant=v, f1=X.macro_f1(y, sims[v], K)) for v in EMB_VARIANTS]
    return dict(selected=chosen, emb_variant=pick_variant(emb)["variant"], dev_scores=scores,
                dev_emb_scores=emb)


def current_hashes():
    h = {f: X.file_sha(ROOT / f) for f in HASHED}
    h["src"] = C.check_sha()
    for n in JUDGE:
        h[f"tables/{n}.csv"] = X.file_sha(OUT / "tables" / f"{n}.csv")
    classes, y, texts, groups = load_table(DEV)
    h["lt_dev rows"] = str(stable_seed(*classes, *map(int, y), *texts, *groups))
    h["llm/examples.json"] = X.file_sha(OUT / "llm" / "examples.json")
    return h


def freeze(result):
    path = OUT / "selected.json"
    assert not path.exists()
    result = dict(result, hashes=current_hashes(), frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf8")
    (OUT / "selected.sha256").write_text(X.file_sha(tmp), encoding="utf8")
    os.replace(tmp, path)       # the hash is on disk before selected.json appears
    log(f"selected.json frozen: {result['selected']} EMB-ZS ({result['emb_variant']})")


def verify_frozen():
    path = OUT / "selected.json"
    assert X.file_sha(path) == (OUT / "selected.sha256").read_text(encoding="utf8"), \
        "selected.json changed"
    s = json.loads(path.read_text(encoding="utf8"))
    now = current_hashes()
    assert now == s["hashes"], f"files changed after freezing: " \
        f"{[k for k in now if now[k] != s['hashes'].get(k)]}"
    return s


def assert_not_run():
    """Before freezing nothing may exist that was computed on lt_p1 / lt_p2."""
    found = [p.name for pat in ("llm/lt_p*", "preds/judge_*") for p in OUT.glob(pat)]
    assert not found, f"lt_p1/lt_p2 were run before freezing: {found[:5]}"


def check_plan():
    assert X.file_sha(ROOT / "PARTIAL_PLAN.md") == PLAN_SHA, "PARTIAL_PLAN.md changed"


# ------------------------------------------------------------------ pipeline
def pipeline(workers, *, llm_dev_fn=llm_dev, llm_judge_fn=llm_judge, encoder=None):
    check_plan()
    if not (OUT / "selected.json").exists():
        assert_not_run()
    if encoder is None:
        from src.llm import Encoder
        encoder = Encoder()
    write_tables()
    if not (OUT / "selected.json").exists():
        llm_dev_fn()
        jobs = table_jobs(DEV, encoder, labels_of(DEV, "COT128"), dev_runs(), (0,),
                          lambda method, m, lr, tau, f, r: dev_path(method, lr, tau, f))
        run_jobs(jobs, workers)
        assert_not_run()
        freeze(select_on_dev(encoder))
    s = verify_frozen()
    llm_judge_fn()
    for name in JUDGE:
        path = OUT / "preds" / f"judge_{name}_EMB-ZS.npz"
        if not path.exists():
            X.save_npz(path, **emb_zs(name, encoder, load_examples()))
    jobs = []
    for name in JUDGE:
        jobs += table_jobs(name, encoder, labels_of(name, "COT128"), judge_runs(s["selected"]), REPS,
                           lambda method, m, lr, tau, f, r, name=name: judge_path(name, method, m, f, r),
                           small=labels_of(name, "SMALL"))
    run_jobs(jobs, workers)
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
