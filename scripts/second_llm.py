"""SECOND_LLM_PLAN.md (frozen): the PARTIAL / V1 comparisons with a second large model
(Phi-4-mini). Resumable.

Order: LLM on lt_dev (format check, EMB-ZS (c) examples, SYN generation) -> SYN grid on lt_dev ->
freeze selected.json -> LLM on lt_p1/lt_p2 -> EMB-ZS, FED-S, LOCAL-S, SYN judging runs ->
re-check hashes. Scoring of the judging runs is done only by second_llm_report.py. True labels are
used here only to score the SYN development grid (and inside the reused partial functions for
folds and the client split).
Everything is written under results_second_llm/; results_partial/, results_server_gen/ and data/
are only read. partial.OUT is never changed: the frozen tables are loaded from it.
Usage: python scripts/second_llm.py [--workers 6] [--selfcheck [--dtype float16]]
"""
import argparse
import contextlib
import json
import multiprocessing as mp
import os
import pathlib
import sqlite3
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
import server_gen as G
from src import fl
from src import llm as L
from src.methods import stable_seed

OUT = ROOT / "results_second_llm"
SERVER_GEN_OUT = ROOT / "results_server_gen"             # read only
PLAN_SHA = "2b25c1070f66bbe931af9dc372567167a3ebe5adc0e607a4b8b5cf0fd0e4fe60"

MODEL_KEY = "phi4mini"
MODEL_NAME = "microsoft/Phi-4-mini-instruct"
REVISION = "cfbefacb99257ffa30c83adab238a50856ac3083"
SNAPSHOT = (pathlib.Path(os.environ["HF_HOME"]) / "hub" / "models--microsoft--Phi-4-mini-instruct"
            / "snapshots" / REVISION)                    # HF_HOME is set by src.llm
WEIGHTS = {
    "model-00001-of-00002.safetensors":
        "bc703090b63eda16f639fa4de7ac54635c23105ab1da2f6ec4d3403151d38ee6",
    "model-00002-of-00002.safetensors":
        "7ff79b9d2d31076bac2663393451f6530f4fc8ca49b09002116c92c373dba983",
}
DTYPE = "float16"               # decided by --selfcheck, see the deviation record of the plan
DTYPES = ("float16", "bfloat16")
SELFCHECK_SEED = 9999           # the G2 sample of --selfcheck; no formal run uses this seed
ROPE_LIMIT = 4096               # above this longrope switches to long_factor

SYN_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
SYN_ROUNDS = (1, 2, 5, 20, 50, 100, 200)
FORMAT_ROWS = 200
SELFCHECK_ROWS = 24
EMB_VARIANT = "c"
HASHED = ("SECOND_LLM_PLAN.md", "scripts/second_llm.py", "scripts/second_llm_report.py",
          "scripts/partial.py", "scripts/partial_report.py", "scripts/server_gen.py",
          "scripts/server_gen_report.py", "scripts/distill.py", "scripts/distill_report.py",
          "scripts/control_two_call.py", "scripts/control_two_call_report.py", "scripts/round3.py")


class TechnicalFailure(RuntimeError):
    """The only reason the plan allows for another model. Nothing is switched automatically."""


def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "run.log", "a", encoding="utf8") as f:
        f.write(line + "\n")


@contextlib.contextmanager
def redirected():
    """control_two_call (GPU wait, out-of-memory) and server_gen.sample_batch log through module
    globals that point to old result folders: send them to results_second_llm meanwhile."""
    old = C.OUT, C.log, G.log
    C.OUT, C.log, G.log = OUT, log, log
    try:
        yield
    finally:
        C.OUT, C.log, G.log = old


# ------------------------------------------------------------------ paths (all under OUT)
def llm_path(name, method):
    return OUT / "llm" / f"{name}_{method}.npz"


def raw_path(prompt, r, call):
    return OUT / "llm" / f"raw_{prompt}_r{r}_c{call}.json"


def syn_path(prompt, r):
    return OUT / "llm" / f"syn_{prompt}_r{r}.json"


def counts_path(prompt, r):
    return OUT / "llm" / f"counts_{prompt}_r{r}.json"


def examples_raw_path():
    return OUT / "llm" / "examples_raw.json"


def examples_path():
    return OUT / "llm" / "examples.json"


def format_path():
    return OUT / "llm" / "format_check.json"


def dev_path(prompt, lr, r):
    return OUT / "preds" / f"dev_{prompt}_lr{lr:g}_r{r}.npz"


def judge_path(name, method, m, f, r):
    return OUT / "preds" / f"judge_{name}_{method}_m{m}_f{f}_r{r}.npz"


def emb_path(name):
    return OUT / "preds" / f"judge_{name}_EMB-ZS.npz"


def syn_judge_path(name, prompt, r):
    return OUT / "preds" / f"judge_{name}_SYN-{prompt}_r{r}.npz"


def llm_labels(name, method):
    return np.load(llm_path(name, method))["probs"].argmax(1)


# ------------------------------------------------------------------ model files
def weights_sha():
    """file name -> sha256 of the two weight files. Stored under OUT and computed again only when
    size or modification time of a file changes. Stops if a file is missing or differs."""
    store = OUT / "weights_sha.json"
    known = G.read_json(store) if store.exists() else {}
    out = {}
    for name, want in WEIGHTS.items():
        path = SNAPSHOT / name
        assert path.exists(), f"model file missing (download not finished?): {path}"
        st = path.stat()
        key = [str(path), st.st_size, st.st_mtime_ns]
        entry = known.get(name)
        if entry is None or entry["key"] != key:
            log(f"hashing {name} ({st.st_size} bytes)")
            entry = known[name] = dict(key=key, sha=X.file_sha(path))
            G.write_json(store, known)
        assert entry["sha"] == want, f"{name}: sha256 {entry['sha']} is not the one in the plan"
        out[name] = entry["sha"]
    return out


# ------------------------------------------------------------------ the model
def check_finite(module, inputs, output):
    """Forward hook of lm_head: every logit, classification and generation alike."""
    if not bool(torch.isfinite(output).all()):
        raise TechnicalFailure(f"NaN/inf in the logits of {MODEL_NAME}")


def check_positions(module, args, kwargs):
    """Forward pre-hook of the rotary embedding: longrope must stay on short_factor."""
    position = kwargs.get("position_ids", args[1] if len(args) > 1 else None)
    top = int(position.max()) + 1
    assert top <= ROPE_LIMIT, f"sequence of {top} tokens is above {ROPE_LIMIT}"


class Phi4Mini(L.LLM):
    """src.llm.LLM for a model that is not in src.llm.MODELS (src is not touched)."""

    def __init__(self, batch_size=24, cache_path=None, dtype=None):  # LLM.__init__ reads MODELS[key]
        self.dtype = dtype or DTYPE
        self.key, self.name = MODEL_KEY, MODEL_NAME
        self.batch_size = batch_size
        self.cache = L.Cache(cache_path or OUT / "llm" / "cache.sqlite")
        self.model = self.tok = None
        self._prefix = {}
        self.generated = {"label": 0, "note": 0}

    def _load(self):
        if self.model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer
        weights_sha()
        self.tok = AutoTokenizer.from_pretrained(str(SNAPSHOT), trust_remote_code=False,
                                                 local_files_only=True)
        self.tok.padding_side = "left"
        assert self.tok.pad_token is not None, "the tokenizer has no pad token"
        self.letter_ids(16)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(SNAPSHOT), dtype=getattr(torch, self.dtype), trust_remote_code=False,
                local_files_only=True)
            model = model.to("cuda").eval()
        except Exception as e:
            if "out of memory" in str(e).lower():
                raise
            raise TechnicalFailure(f"{self.name} cannot be loaded: {e}") from e
        model.lm_head.register_forward_hook(check_finite)
        model.model.rotary_emb.register_forward_pre_hook(check_positions, with_kwargs=True)
        self.model = model

    def letter_ids(self, n):
        ids = []
        for letter in L.LETTERS[:n]:
            enc = self.tok.encode(letter, add_special_tokens=False)
            if len(enc) != 1:
                raise TechnicalFailure(f"class letter {letter} is not a single token: {enc}")
            ids.append(enc[0])
        return ids

    def label_probs(self, prompts, n_classes):
        probs = super().label_probs(prompts, n_classes)
        if not np.isfinite(probs).all():
            raise TechnicalFailure("NaN/inf in the label probabilities")
        return probs

    def top_tokens(self, prompts):
        """Next token of highest probability over the whole vocabulary."""
        self._load()
        out = []
        for i in range(0, len(prompts), self.batch_size):
            with torch.inference_mode():
                out += self._next_logits(prompts[i:i + self.batch_size]).argmax(-1).tolist()
        return out

    def unload(self):
        self._prefix = {}           # KV caches of the shared heads are on the GPU
        super().unload()


def load_llm():
    C.wait_for_gpu()
    llm = Phi4Mini()
    llm._load()
    return llm


# ------------------------------------------------------------------ encoder
class ChainCache:
    """Embeddings of earlier runs are read (read only) from data/emb_cache.sqlite, so the features
    of the tables are those of PARTIAL; new ones go to results_second_llm."""

    def __init__(self, old_path, new_path):
        self.new = L.Cache(new_path)
        old_path = pathlib.Path(old_path)
        self.old = None
        if old_path.exists():
            self.old = L.Cache.__new__(L.Cache)         # Cache() would open it for writing
            self.old.db = sqlite3.connect(old_path.resolve().as_uri() + "?mode=ro", uri=True,
                                          timeout=60)

    def get(self, keys):
        out = self.old.get(keys) if self.old else {}
        out.update(self.new.get([k for k in keys if k not in out]))
        return out

    def put(self, items):
        self.new.put(items)


def make_encoder():
    path = OUT / "emb_cache.sqlite"
    enc = L.Encoder(cache_path=path)
    enc.cache = ChainCache(ROOT / "data" / "emb_cache.sqlite", path)
    return enc


# ------------------------------------------------------------------ LLM stage, lt_dev only
def format_check(llm):
    """Share of the first 200 lt_dev rows whose most probable token is a class letter."""
    classes, _, texts, _ = P.load_table(P.DEV)
    prompts = [L.label_prompt(classes, str(t), 0, 0) for t in texts[:FORMAT_ROWS]]
    letters = set(llm.letter_ids(len(classes)))
    top = llm.top_tokens(prompts)
    hits = sum(t in letters for t in top)
    G.write_json(format_path(), dict(rows=len(top), letters=hits, share=hits / len(top), top=top))
    log(f"format check: {hits}/{len(top)} top tokens are class letters")


def greedy_batch(llm, prompts, classes):
    """One greedy call per class -> [{class, text, ended}]; halved when memory runs out."""
    oom = False
    try:
        with torch.inference_mode():
            inp = llm._encode(prompts)
            out = llm.model.generate(**inp, max_new_tokens=P.EXAMPLE_TOKENS, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     pad_token_id=llm.tok.pad_token_id)
    except Exception as e:
        if "out of memory" not in str(e).lower() or len(prompts) <= 1:
            raise
        oom = True
    if oom:
        inp = out = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        half = len(prompts) // 2
        log(f"  out of memory on {len(prompts)} prompts, split")
        return (greedy_batch(llm, prompts[:half], classes[:half])
                + greedy_batch(llm, prompts[half:], classes[half:]))
    new = out[:, inp["input_ids"].shape[1]:]
    eos = llm.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    ended = [bool(eos & set(row)) for row in new.tolist()]
    texts = llm.tok.batch_decode(new, skip_special_tokens=True)
    return [dict({"class": c}, text=t, ended=f) for c, t, f in zip(classes, texts, ended)]


def gen_examples(classes, llm_fn):
    """EMB-ZS (c): class names only. Raw outputs kept, lines cleaned with server_gen's rule."""
    classes = list(classes)
    if examples_path().exists():
        return
    if not examples_raw_path().exists():
        outputs = greedy_batch(llm_fn(), [P.EXAMPLE_PROMPT.format(c) for c in classes], classes)
        G.write_json(examples_raw_path(), dict(template=P.EXAMPLE_PROMPT,
                                               max_new_tokens=P.EXAMPLE_TOKENS, outputs=outputs))
    outputs = G.read_json(examples_raw_path())["outputs"]
    assert [o["class"] for o in outputs] == classes
    data = {o["class"]: G.clean_lines(o["text"], o["ended"]) for o in outputs}
    assert all(data.values()), "a class has no example line"
    G.write_json(examples_path(), data)
    log(f"EMB-ZS examples: {sum(o['ended'] for o in outputs)}/{len(outputs)} ended, "
        + ", ".join(f"{c} {len(v)}" for c, v in data.items()))


def generate(classes, llm_fn):
    """SYN data of every (prompt, repetition), as server_gen.generate but under OUT, and a class
    with fewer than 30 lines marks that (prompt, repetition) as failed instead of stopping."""
    classes = list(classes)
    for prompt in G.PROMPTS:
        for r in G.REPS:
            if counts_path(prompt, r).exists():         # written last
                continue
            raws = []
            for call in range(G.N_CALLS):
                path, seed = raw_path(prompt, r, call), G.gen_seed(prompt, r, call)
                if not path.exists():
                    llm = llm_fn()
                    t0 = time.time()
                    outputs, batches = G.sample_batch(llm, prompt, classes, seed)
                    G.write_json(path, dict(prompt=prompt, rep=r, call=call, seed=seed,
                                            template=G.PROMPTS[prompt], batches=batches,
                                            outputs=outputs))
                    log(f"  generated {path.name}: {sum(o['ended'] for o in outputs)}/"
                        f"{len(outputs)} ended, {time.time() - t0:.0f} s")
                raw = G.read_json(path)
                assert (raw["seed"], raw["template"]) == (seed, G.PROMPTS[prompt]) and \
                    [o["class"] for o in raw["outputs"]] == classes, f"{path.name} does not match"
                raws.append(raw)
            data, counts = G.build_syn(raws, classes)
            short = {c: len(v) for c, v in data.items() if len(v) < G.MIN_LINES}
            if short:
                log(f"FAILED {prompt} r{r}: classes under {G.MIN_LINES} lines: {short}")
            else:
                G.write_json(syn_path(prompt, r), data)
                log(f"syn {prompt} r{r}: {sum(map(len, data.values()))} lines")
            G.write_json(counts_path(prompt, r), counts)


def failures():
    """prompt -> {repetition: {class: lines}} of the failed (prompt, repetition) pairs."""
    out = {}
    for prompt in G.PROMPTS:
        for r in G.REPS:
            counts = G.read_json(counts_path(prompt, r))
            short = {c: v["kept"] for c, v in counts.items() if v["kept"] < G.MIN_LINES}
            if short:
                out.setdefault(prompt, {})[str(r)] = short
    return out


def valid_prompts():
    failed = failures()
    return [p for p in G.PROMPTS if p not in failed]


def llm_dev(llm_fn):
    """Everything the LLM does before freezing. The model is loaded only if something is left."""
    holder = []

    def get():
        if not holder:
            holder.append(llm_fn())
        return holder[0]

    classes = P.load_table(P.DEV)[0]
    if not format_path().exists():
        format_check(get())
    gen_examples(classes, get)
    generate(classes, get)
    if holder:
        holder[0].unload()


# ------------------------------------------------------------------ LLM stage, judging tables
def run_labels(llm, name, method):
    classes, _, texts, groups = P.load_table(name)
    log(f"LLM {llm.key} {name} {method}: start ({len(texts)} rows, {len(classes)} classes)")
    t0 = time.time()
    out = C.Runner(llm, classes, texts, groups).run(method)
    assert np.isfinite(out["probs"]).all()
    X.save_npz(llm_path(name, method), **out)
    log(f"LLM {llm.key} {name} {method}: done in {time.time() - t0:.0f} s")


def llm_judge(llm_fn):
    assert (OUT / "selected.json").exists(), "the judging tables need a frozen selected.json"
    todo = [(n, m) for n in P.JUDGE for m in ("ZERO", "COT128") if not llm_path(n, m).exists()]
    if not todo:
        return
    llm = llm_fn()
    for name, method in todo:
        run_labels(llm, name, method)
    log(f"newly generated: {llm.generated}")
    llm.unload()


# ------------------------------------------------------------------ training jobs
def train_jobs(name, encoder, cot, selected):
    """FED-S and LOCAL-S of one judging table, built by partial.table_jobs: only `cot` differs
    from PARTIAL. LOCAL-S once, for the largest m (the smaller S are nested in it)."""
    def one(method, m):
        s = selected[method]
        return (method, m, s["lr"], 0.0, (s["rounds"],))

    runs = [one("FED-S", m) for m in P.FED_MS] + [one("LOCAL-S", max(P.LOCAL_MS))]
    return P.table_jobs(name, encoder, cot, runs, P.REPS,
                        lambda method, m, lr, tau, f, r: judge_path(name, method, m, f, r))


def syn_arrays(prompt, r, classes, encoder):
    data = G.read_json(syn_path(prompt, r))
    texts = [s for c in classes for s in data[c]]
    y = np.repeat(np.arange(len(classes)), [len(data[c]) for c in classes])
    return fl.build_features(encoder(texts), np.zeros(len(texts)), np.zeros(len(texts))), y


def dev_jobs(encoder, prompts):
    if not prompts:
        return []
    classes, _, _, Xf = P.features(P.DEV, encoder)     # the dev labels are dropped here
    jobs = []
    for prompt in prompts:
        for r in G.REPS:
            syn = syn_arrays(prompt, r, classes, encoder)
            jobs += [G.job_of(syn, Xf, len(classes), r, lr, SYN_ROUNDS, dev_path(prompt, lr, r))
                     for lr in SYN_LRS]
    return jobs


def syn_judge_jobs(encoder, per_prompt):
    jobs = []
    for name in P.JUDGE:
        classes, _, _, Xf = P.features(name, encoder)
        for prompt, s in per_prompt.items():
            jobs += [G.job_of(syn_arrays(prompt, r, classes, encoder), Xf, len(classes), r, s["lr"],
                              (s["rounds"],), syn_judge_path(name, prompt, r)) for r in G.REPS]
    return jobs


def run_jobs(jobs, run_job, workers):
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


def emb_judge(encoder):
    examples = G.read_json(examples_path())
    for name in P.JUDGE:
        if emb_path(name).exists():
            continue
        classes, _, texts, _ = P.load_table(name)
        vectors = P.class_vectors(EMB_VARIANT, classes, encoder, examples)
        X.save_npz(emb_path(name), c=P.cosine(encoder(list(texts)), vectors))


# ------------------------------------------------------------------ selection and freezing
def edges(row):
    return dict(lr_edge=row["lr"] in (min(SYN_LRS), max(SYN_LRS)),
                rounds_edge=row["rounds"] in (min(SYN_ROUNDS), max(SYN_ROUNDS)))


def select_on_dev():
    prompts = valid_prompts()
    scores = []
    if prompts:
        classes, y, _, _ = P.load_table(P.DEV)
    for prompt in prompts:
        for lr in SYN_LRS:
            z = [np.load(dev_path(prompt, lr, r)) for r in G.REPS]
            for rounds in SYN_ROUNDS:
                f1 = [X.macro_f1(y, x[f"probs{rounds}"], len(classes)) for x in z]
                scores.append(dict(prompt=prompt, lr=lr, rounds=rounds, f1=float(np.mean(f1))))
    per_prompt = {}
    for p in prompts:
        best = G.pick_setting([r for r in scores if r["prompt"] == p])
        per_prompt[p] = dict(best, **edges(best))
    chosen = G.pick_setting(scores)["prompt"] if scores else None
    return dict(per_prompt=per_prompt, prompt=chosen, failed=failures(), dev_scores=scores)


def partial_settings():
    """lr and rounds of FED-S and LOCAL-S as frozen by PARTIAL (its hashes are checked)."""
    s = P.verify_frozen()
    return {m: s["selected"][m] for m in ("FED-S", "LOCAL-S")}


def current_hashes():
    h = {f: X.file_sha(ROOT / f) for f in HASHED}
    h["src"] = C.check_sha()
    for n in P.JUDGE:
        h[f"results_partial/tables/{n}.csv"] = X.file_sha(P.OUT / "tables" / f"{n}.csv")
        h[f"results_partial/llm/{n}_COT128.npz"] = X.file_sha(P.llm_path(n, "COT128"))
    for label, folder, names in (
            ("results_partial", P.OUT, ("selected.json", "summary.csv", "PARTIAL.md")),
            ("results_server_gen", SERVER_GEN_OUT,
             ("selected.json", "summary.csv", "SERVER_GEN.md"))):
        for f in names:
            h[f"{label}/{f}"] = X.file_sha(folder / f)
    classes, y, texts, groups = P.load_table(P.DEV)
    h["lt_dev rows"] = str(stable_seed(*classes, *map(int, y), *texts, *groups))
    for p in sorted((OUT / "llm").glob("*.json")):
        h[f"llm/{p.name}"] = X.file_sha(p)
    h["preds/dev_*"] = G.files_sha(list((OUT / "preds").glob("dev_*")))
    for name, sha in weights_sha().items():
        h[f"weights/{name}"] = sha
    for p in sorted(SNAPSHOT.iterdir()):
        if p.is_file() and p.name not in WEIGHTS:
            h[f"snapshot/{p.name}"] = X.file_sha(p)
    return h


def assert_not_run():
    """Before freezing nothing may exist that was computed on lt_p1 / lt_p2."""
    found = [p.name for pat in ("llm/lt_p*", "preds/judge_*") for p in OUT.glob(pat)]
    assert not found, f"lt_p1/lt_p2 were run before freezing: {found[:5]}"


def freeze(result):
    path = OUT / "selected.json"
    assert not path.exists()
    assert_not_run()
    need = [format_path(), examples_path()]
    need += [counts_path(p, r) for p in G.PROMPTS for r in G.REPS]
    missing = [p.name for p in need if not p.exists()]
    assert not missing, f"lt_dev stage not finished: {missing}"
    result = dict(result, model=dict(name=MODEL_NAME, revision=REVISION, dtype=DTYPE),
                  hashes=current_hashes(), frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = path.with_suffix(".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(result, indent=2), encoding="utf8")
    (OUT / "selected.sha256").write_text(X.file_sha(tmp), encoding="utf8")
    os.replace(tmp, path)       # the hash is on disk before selected.json appears
    log(f"selected.json frozen: SYN prompt {result['prompt']}, "
        + ", ".join(f"{p} lr {v['lr']:g} rounds {v['rounds']}"
                    for p, v in result["per_prompt"].items())
        + f", failed {sorted(result['failed'])}")


def verify_frozen():
    path = OUT / "selected.json"
    assert X.file_sha(path) == (OUT / "selected.sha256").read_text(encoding="utf8"), \
        "selected.json changed"
    s = G.read_json(path)
    now = current_hashes()
    assert now == s["hashes"], f"files changed after freezing: " \
        f"{[k for k in set(now) | set(s['hashes']) if now.get(k) != s['hashes'].get(k)]}"
    return s


def check_plan():
    assert X.file_sha(ROOT / "SECOND_LLM_PLAN.md") == PLAN_SHA, "SECOND_LLM_PLAN.md changed"


# ------------------------------------------------------------------ self check (lt_dev, no scores)
def selfcheck(dtype=None):
    """Prefix KV cache against one full forward, and left-padded batch against single greedy
    generation, rows whose two best class letters are exactly tied, and one sampled G2 call per class.
    First 24 lt_dev rows. No label is read."""
    dtype = dtype or DTYPE
    classes, _, texts, _ = P.load_table(P.DEV)
    texts = [str(t) for t in texts[:SELFCHECK_ROWS]]
    C.wait_for_gpu()
    llm = Phi4Mini(cache_path=":memory:", dtype=dtype)
    llm._load()
    ids = llm.letter_ids(len(classes))
    enc = lambda s: llm.tok.encode(s, add_special_tokens=False)
    prompts = [L.label_prompt(classes, t, 0, 0) for t in texts]
    split_same, lengths = 0, []
    for p in prompts:
        chat = llm._chat(p)
        head = chat[:chat.index("\n\n", chat.index("\nCategories:\n"))]
        split_same += enc(head) + enc(chat[len(head):]) == enc(chat)
        lengths.append(len(enc(chat)))
    with torch.inference_mode():
        cached = torch.softmax(llm._next_logits(prompts)[:, ids].float(), -1).cpu().numpy()
        full, tied = [], 0
        for p in prompts:
            x = torch.tensor([enc(llm._chat(p))], device="cuda")
            logits = llm.model(input_ids=x, logits_to_keep=1).logits[0, -1, ids]
            top = logits.float().topk(2).values
            tied += bool(top[0] == top[1])
            full.append(torch.softmax(logits.float(), -1).cpu().numpy())
    full = np.stack(full)
    diff = np.abs(cached - full).max(1)

    def greedy(batch):
        with torch.inference_mode():
            inp = llm._encode(batch)
            out = llm.model.generate(**inp, max_new_tokens=128, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=llm.tok.pad_token_id)
        eos = set(llm.model.generation_config.eos_token_id)
        rows = []
        for row in out[:, inp["input_ids"].shape[1]:].tolist():
            end = next((i for i, t in enumerate(row) if t in eos), len(row))
            rows.append(row[:end])
        return rows

    cot = [C.cot128_prompt(classes, t) for t in texts]
    batch, single = greedy(cot), [greedy([p])[0] for p in cot]
    common = []
    for a, b in zip(batch, single):
        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        common.append(n / max(len(a), len(b), 1))
    # second-call label probabilities after the batch text and after the single text
    second = []
    for rows in (batch, single):
        described = [C.augmented("COT128", t, llm.tok.decode(o, skip_special_tokens=True).strip())
                     for t, o in zip(texts, rows)]
        with torch.inference_mode():
            logits = llm._next_logits([L.label_prompt(classes, t, 0, 0) for t in described])
            second.append(torch.softmax(logits[:, ids].float(), -1).argmax(1).tolist())
    # one sampled G2 call per class: the lm_head hook stops on NaN/inf; nothing goes to llm/
    sample, _ = G.sample_batch(llm, "G2", list(classes), SELFCHECK_SEED)
    lines = {o["class"]: G.clean_lines(o["text"], o["ended"]) for o in sample}
    rope = llm.model.config.rope_parameters
    dim = int(llm.model.config.hidden_size // llm.model.config.num_attention_heads
              * rope["partial_rotary_factor"])
    want = 1.0 / (torch.tensor(rope["short_factor"], dtype=torch.float32)
                  * rope["rope_theta"] ** (torch.arange(0, dim, 2).float() / dim))
    inv = llm.model.model.rotary_emb.inv_freq
    res = dict(
        dtype=dtype, finite=True, rows=len(texts), split_tokens_identical=int(split_same),
        tied_top2_rows=int(tied),
        max_label_prob_diff=float(diff.max()), mean_label_prob_diff=float(diff.mean()),
        argmax_same=int((cached.argmax(1) == full.argmax(1)).sum()),
        greedy_identical=sum(a == b for a, b in zip(batch, single)),
        greedy_mean_common_prefix=float(np.mean(common)),
        second_call_argmax_same=sum(a == b for a, b in zip(*second)),
        inv_freq_dtype=str(inv.dtype),
        inv_freq_max_rel_diff=float(((inv.float().cpu() - want).abs() / want).max()),
        max_label_tokens=max(lengths),
        max_generation_prompt_tokens=max(len(enc(llm._chat(p))) for p in
                                         cot + [P.EXAMPLE_PROMPT.format(c) for c in classes]
                                         + [t.format(c) for t in G.PROMPTS.values()
                                            for c in classes]),
        max_new_tokens=max(P.EXAMPLE_TOKENS, G.MAX_NEW), rope_limit=ROPE_LIMIT,
        g2_seed=SELFCHECK_SEED, g2_ended=sum(o["ended"] for o in sample),
        g2_lines={c: len(v) for c, v in lines.items()},
        g2_first_lines={c: v[:3] for c, v in lines.items()})
    llm.unload()
    G.write_json(OUT / ("selfcheck.json" if dtype == "bfloat16" else f"selfcheck_{dtype}.json"), res)
    log(f"selfcheck: { {k: v for k, v in res.items() if k != 'g2_first_lines'} }")
    return res


# ------------------------------------------------------------------ pipeline
def pipeline(workers, *, llm_fn=load_llm, encoder=None):
    check_plan()
    with redirected():
        frozen = (OUT / "selected.json").exists()
        if not frozen:
            assert_not_run()
        selected = partial_settings()
        if not frozen:
            llm_dev(llm_fn)
        if encoder is None:
            encoder = make_encoder()
        if not frozen:
            run_jobs(dev_jobs(encoder, valid_prompts()), G.run_job, workers)
            freeze(dict(select_on_dev(), partial_selected=selected))
        s = verify_frozen()
        llm_judge(llm_fn)
        emb_judge(encoder)
        jobs = []
        for name in P.JUDGE:
            jobs += train_jobs(name, encoder, llm_labels(name, "COT128"), s["partial_selected"])
        run_jobs(jobs, P.run_job, workers)
        run_jobs(syn_judge_jobs(encoder, s["per_prompt"]), G.run_job, workers)
        verify_frozen()
        log("ALL DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--dtype", choices=DTYPES, help="with --selfcheck only (default: DTYPE)")
    args = ap.parse_args()
    assert args.selfcheck or args.dtype is None, "--dtype is for --selfcheck; the run uses DTYPE"
    check_plan()
    sha = C.check_sha()
    log(f"start{' selfcheck' if args.selfcheck else ''}, src sha {sha}, pid {os.getpid()}")
    if args.selfcheck:
        with redirected():
            selfcheck(args.dtype)
    else:
        pipeline(args.workers)
    C.check_sha()


if __name__ == "__main__":
    main()
