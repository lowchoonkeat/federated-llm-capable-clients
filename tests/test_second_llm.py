"""Checks of scripts/second_llm.py and second_llm_report.py with a fake encoder, a fake LLM,
temporary folders and (for the job test) the stored qwen3 labels of PARTIAL. No model is run and
no score of the new model is computed on any real table."""
import csv
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import control_two_call as C
import distill as X
import partial as P
import partial_report as PR
import second_llm as S
import second_llm_report as SR
import server_gen as G
from src import llm as L
from tests.test_server_gen import FakeLLM
from tests.test_study import fake_encoder, fake_table

PLAN = (S.ROOT / "SECOND_LLM_PLAN.md").read_text(encoding="utf8")
JUDGE_CLASSES = ("Class0", "Class1", "Class2")          # a subset, as 14 of the 16
ROOT = S.ROOT


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return np.array_equal(a, b)


class FakePhi(FakeLLM):
    """FakeLLM of test_server_gen plus what control_two_call.Runner and the format check use."""

    def __init__(self, seen=None, **kw):
        super().__init__(**kw)
        self.key, self.batch_size, self.generated = "fake", 24, {}
        self.cache = SimpleNamespace(get=lambda keys: {})
        self.seen = [] if seen is None else seen        # (kind, frozen at the time of the call)

    def _key(self, kind, prompt):
        return f"{kind}\x00{prompt}"

    def note(self, kind):
        self.seen.append((kind, (S.OUT / "selected.json").exists()))

    def letter_ids(self, n):
        return list(range(n))

    def top_tokens(self, prompts):
        self.note("format")
        return [i % 40 for i in range(len(prompts))]

    def label_probs(self, prompts, n):
        self.note("label")
        return np.stack([np.random.default_rng(sum(map(ord, p))).dirichlet(np.ones(n))
                         for p in prompts]).astype(np.float32)

    def _run(self, kind, prompts, compute):
        self.note(kind)
        return [f"reason {len(p)}" for p in prompts]

    def unload(self):
        pass


# ------------------------------------------------------------------ plan and constants
def test_plan_model_and_grid():
    S.check_plan()
    assert X.file_sha(ROOT / "SECOND_LLM_PLAN.md") == S.PLAN_SHA
    assert f"`{S.MODEL_NAME}`" in PLAN and S.REVISION in PLAN
    for name, sha in S.WEIGHTS.items():
        assert name in PLAN and sha in PLAN
    assert S.SYN_LRS == (1e-4, 3e-4, 1e-3, 3e-3) and S.SYN_ROUNDS == (1, 2, 5, 20, 50, 100, 200)
    assert len(G.PROMPTS) * len(S.SYN_LRS) * len(S.SYN_ROUNDS) == 56
    assert (P.MAIN_M, PR.BOOT_SEED, PR.PERM_SEED, PR.N_RESAMPLE) == (4, 7500, 7501, 10000)
    assert [(h, a, b) for h, a, b, _ in SR.HYPOTHESES] == [
        ("W1", "FED-S@4", "LOCAL-S@4"), ("W2", "FED-S@4", "EMB-ZS"), ("W3", "FED-S@4", "SYN-CLS")]


def test_model_class_does_not_touch_src(tmp_path):
    before = dict(L.MODELS)
    llm = S.Phi4Mini(cache_path=tmp_path / "c.sqlite")
    assert L.MODELS == before and S.MODEL_KEY not in L.MODELS
    assert (llm.key, llm.name) == ("phi4mini", S.MODEL_NAME) and isinstance(llm, L.LLM)
    assert llm._prefix == {} and llm.generated == {"label": 0, "note": 0}
    llm._prefix["x"] = 1
    llm.unload()
    assert llm._prefix == {}
    source = inspect.getsource(S.Phi4Mini._load)
    assert source.count("trust_remote_code=False") == 2 and "getattr(torch, self.dtype)" in source
    assert llm.dtype == S.DTYPE in S.DTYPES
    assert S.Phi4Mini(cache_path=tmp_path / "c.sqlite", dtype="float16").dtype == "float16"
    assert 'padding_side = "left"' in source and S.SNAPSHOT.name == S.REVISION


def test_technical_failures():
    S.check_finite(None, None, torch.zeros(2, 3, dtype=torch.bfloat16))
    for bad in (float("nan"), float("inf")):
        with pytest.raises(S.TechnicalFailure, match="NaN"):
            S.check_finite(None, None, torch.tensor([0.0, bad], dtype=torch.bfloat16))
    llm = S.Phi4Mini.__new__(S.Phi4Mini)
    llm.tok = SimpleNamespace(encode=lambda s, add_special_tokens: [1, 2] if s == "C" else [ord(s)])
    assert llm.letter_ids(2) == [65, 66]
    with pytest.raises(S.TechnicalFailure, match="single token"):
        llm.letter_ids(3)
    S.check_positions(None, (), {"position_ids": torch.tensor([[0, 4095]])})
    with pytest.raises(AssertionError):
        S.check_positions(None, (), {"position_ids": torch.tensor([[4096]])})


def test_weight_hashes(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    monkeypatch.setattr(S, "SNAPSHOT", tmp_path / "snap")
    (tmp_path / "snap").mkdir()
    path = tmp_path / "snap" / "w.safetensors"
    monkeypatch.setattr(S, "WEIGHTS", {"w.safetensors": "0"})
    with pytest.raises(AssertionError, match="missing"):
        S.weights_sha()
    path.write_bytes(b"abc")
    monkeypatch.setattr(S, "WEIGHTS", {"w.safetensors": X.file_sha(path)})
    assert S.weights_sha() == S.WEIGHTS
    with monkeypatch.context() as m:
        m.setattr(X, "file_sha", lambda p: pytest.fail("hashed again"))
        assert S.weights_sha() == S.WEIGHTS                 # stored result
    path.write_bytes(b"abcd")
    with pytest.raises(AssertionError, match="not the one in the plan"):
        S.weights_sha()


def test_embedding_cache_reads_old_and_writes_new(tmp_path):
    old = L.Cache(tmp_path / "old.sqlite")
    old.put([("a", np.arange(3))])
    old.db.close()
    before = (tmp_path / "old.sqlite").read_bytes()
    chain = S.ChainCache(tmp_path / "old.sqlite", tmp_path / "new.sqlite")
    chain.put([("b", np.arange(2))])
    assert set(chain.get(["a", "b", "c"])) == {"a", "b"}
    assert (tmp_path / "old.sqlite").read_bytes() == before
    with pytest.raises(Exception, match="readonly"):
        chain.old.put([("c", 1)])


# ------------------------------------------------------------------ jobs equal to PARTIAL
def test_jobs_equal_partial_except_pseudo_labels(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "OUT", tmp_path)
    ps = json.loads((P.OUT / "selected.json").read_text(encoding="utf8"))["selected"]
    mine_sel = {m: ps[m] for m in ("FED-S", "LOCAL-S")}
    keys = ("X_test", "idx", "C", "seed", "lr", "snapshots", "kind", "tau")
    for name in P.JUDGE:
        cot = P.labels_of(name, "COT128")               # qwen3
        theirs = P.table_jobs(name, fake_encoder, cot, P.judge_runs(ps), P.REPS,
                              lambda method, m, lr, tau, f, r: f"{name}_{method}_m{m}_f{f}_r{r}",
                              small=P.labels_of(name, "SMALL"))
        theirs = {j["path"]: j for j in theirs
                  if j["path"].split("_")[2] in ("FED-S", "LOCAL-S")}
        mine = S.train_jobs(name, fake_encoder, cot, mine_sel)
        assert len(mine) == len(theirs) == 5 * 5 * 5
        for j in mine:
            stem = Path(j["path"]).stem
            assert Path(j["path"]).parent == tmp_path / "preds" and stem.startswith("judge_")
            other = theirs[stem[len("judge_"):]]
            assert all(same(j[k], other[k]) for k in keys), (stem, "settings")
            assert same(j["clients"], other["clients"]), stem          # client numbers, X, labels
        if name == "lt_p1":         # other pseudo labels: only the labels change
            new = S.train_jobs(name, fake_encoder, (cot + 1) % 14, mine_sel)
            for a, b in zip(mine, new):
                assert all(same(a[k], b[k]) for k in keys)
                for (k1, x1, y1), (k2, x2, y2) in zip(a["clients"], b["clients"]):
                    assert k1 == k2 and np.array_equal(x1, x2)
                    assert np.array_equal((y1 + 1) % 14, y2)


# ------------------------------------------------------------------ generation failures
def build_counts(monkeypatch, tmp_path, short):
    """S.generate with a fake LLM that writes 29 lines where short(prompt, call) says so."""
    monkeypatch.setattr(S, "OUT", tmp_path)
    for name, value in (("N_CALLS", 1), ("REPS", (0, 1))):
        monkeypatch.setattr(G, name, value)

    class Short(FakePhi):
        def generate(self, input_ids, **kw):
            prompt = "G1" if "example bank transaction" in self.batch[0] else "G2"
            self.n_lines = 29 if short(prompt, len(self.calls)) else 60
            return super().generate(input_ids, **kw)

    llm = Short()
    with S.redirected():
        S.generate(["Pets", "Toys"], lambda: llm)
    return llm


def test_one_prompt_fails(monkeypatch, tmp_path):
    llm = build_counts(monkeypatch, tmp_path, lambda p, call: p == "G1" and call == 0)
    assert len(llm.calls) == 4                      # every (prompt, repetition) is still generated
    assert list(S.failures()) == ["G1"] and list(S.failures()["G1"]) == ["0"]
    assert S.valid_prompts() == ["G2"]
    assert not S.syn_path("G1", 0).exists() and S.syn_path("G1", 1).exists()
    assert "FAILED G1 r0" in (tmp_path / "run.log").read_text(encoding="utf8")
    with S.redirected():
        S.generate(["Pets", "Toys"], lambda: pytest.fail("nothing left to generate"))


def test_both_prompts_fail(monkeypatch, tmp_path):
    build_counts(monkeypatch, tmp_path, lambda p, call: True)
    assert S.valid_prompts() == [] and S.dev_jobs(fake_encoder, []) == []
    s = S.select_on_dev()
    assert s["prompt"] is None and s["per_prompt"] == {} and s["dev_scores"] == []
    assert set(s["failed"]) == {"G1", "G2"}
    c = lambda a, b: dict(diff=.05, lo=.03, hi=.07, p=.0001, per=[.05, .05], positive=10)
    H = SR.judge(c, has_w3=False)
    assert H["W3"] is None and H["W1"]["holm"] == pytest.approx(.0003) and not H["W2"]["failed"]
    text = SR.conclusions(H)
    assert any("无法判定" in t for t in text) and SR.ALL_PASS not in text


# ------------------------------------------------------------------ grid and ties
def test_grid_ties_and_edges(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "OUT", tmp_path)
    monkeypatch.setattr(S, "syn_arrays", lambda p, r, classes, enc: (np.zeros((2, 3)), np.arange(2)))
    monkeypatch.setattr(P, "features", lambda name, enc: (("a", "b"), None, None, np.zeros((4, 3))))
    jobs = S.dev_jobs(fake_encoder, ["G1", "G2"])
    assert len(jobs) == 2 * 4 * 5 and len({j["path"] for j in jobs}) == 40
    assert {j["snapshots"] for j in jobs} == {S.SYN_ROUNDS} and {j["lr"] for j in jobs} == set(S.SYN_LRS)
    assert {j["seed"] for j in jobs} == {7600 + r for r in range(5)}
    row = lambda prompt, lr, rounds, f1: dict(prompt=prompt, lr=lr, rounds=rounds, f1=f1)
    rows = [row("G2", 1e-4, 5, .5), row("G1", 3e-4, 2, .5), row("G2", 1e-4, 2, .5),
            row("G1", 1e-4, 2, .5)]
    assert G.pick_setting(rows) == rows[3] and G.pick_setting(rows[:3]) == rows[2]
    assert S.edges(row("G1", 1e-4, 5, 0)) == dict(lr_edge=True, rounds_edge=False)
    assert S.edges(row("G1", 1e-3, 200, 0)) == dict(lr_edge=False, rounds_edge=True)
    assert S.edges(row("G1", 3e-3, 1, 0)) == dict(lr_edge=True, rounds_edge=True)


def test_conclusion_rules():
    good = dict(diff=.03, lo=.01, hi=.05, p=.001, per=[.02, .04], positive=8)
    results = {"FED-S@4|LOCAL-S@4": good, "FED-S@4|EMB-ZS": good, "FED-S@4|SYN-CLS": good}
    compare = lambda a, b: dict(results[f"{a}|{b}"])
    text = SR.conclusions(SR.judge(compare, True))
    assert SR.ALL_PASS in text and all(t in text for t in SR.FIXED)
    results["FED-S@4|EMB-ZS"] = dict(good, diff=.01)
    text = "\n".join(SR.conclusions(SR.judge(compare, True)))
    assert "依赖所用大模型" in text and SR.ALL_PASS not in text and "方向相反" not in text
    results["FED-S@4|EMB-ZS"] = dict(diff=-.05, lo=-.08, hi=-.02, p=.001, per=[-.05, -.05], positive=0)
    assert "方向相反" in "\n".join(SR.conclusions(SR.judge(compare, True)))


# ------------------------------------------------------------------ fake world, end to end
def world(monkeypatch, base):
    """Fake tables, fake old results, small grid; the new results go to base/second."""
    new, old, sg = base / "second", base / "partial", base / "server_gen"
    for module, name, value in (
            (S, "OUT", new), (S, "SERVER_GEN_OUT", sg), (S, "SNAPSHOT", base / "snap"),
            (S, "SYN_ROUNDS", (1, 2)), (S, "SYN_LRS", (1e-3, 3e-3)), (S, "FORMAT_ROWS", 20),
            (G, "REPS", (0, 1)), (G, "N_CALLS", 2), (G, "KEEP", 50),
            (P, "OUT", old), (P, "REPS", (0, 1)), (PR, "N_RESAMPLE", 100)):
        monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(C, "check_sha", lambda: "x")

    def forbidden(*a, **k):
        raise AssertionError("the logs of earlier experiments must not be used")

    for module in (P, X, G, C):
        monkeypatch.setattr(module, "log", forbidden)
    tables = {}
    for name in (P.DEV,) + P.JUDGE:
        t = fake_table(240).copy()
        if name != P.DEV:
            t = t[t["label"].isin(JUDGE_CLASSES)].reset_index(drop=True)
        t["text"] = [f"{name} {s}" for s in t["text"]]
        t["group"] = [s.rsplit(" ", 1)[0] for s in t["text"]]
        tables[name] = t

    def fake_load(name):
        t = tables[name]
        classes = tuple(sorted(t["label"].unique()))
        y = t["label"].map({c: i for i, c in enumerate(classes)}).to_numpy(np.int64)
        return classes, y, t["text"].to_numpy(object), t["group"].to_numpy(object)

    monkeypatch.setattr(P, "load_table", fake_load)
    selected = {"FED-S": {"rounds": 2, "lr": 3e-3}, "LOCAL-S": {"rounds": 1, "lr": 1e-3}}
    monkeypatch.setattr(S, "partial_settings", lambda: selected)

    fresh = not old.exists()
    if fresh:
        for folder in (old / "tables", old / "llm", sg, base / "snap"):
            folder.mkdir(parents=True)
        (base / "snap" / "w.safetensors").write_bytes(b"weights")
        (base / "snap" / "config.json").write_text("{}", encoding="utf8")
        for name in P.JUDGE:
            tables[name].to_csv(old / "tables" / f"{name}.csv", index=False)
            n = len(tables[name])
            X.save_npz(P.llm_path(name, "COT128"),
                       probs=np.random.default_rng(n).dirichlet(np.ones(3), n))
        head = ("kind,table,name,macro_f1,accuracy,diff,ci_lo,ci_hi,sens_lo,sens_hi,p,holm_p,"
                "positive,passed\n")
        (old / "summary.csv").write_text(
            head + "method,mean,FED-S@4,0.3,0.4,,,,,,,,,\n"
            "hypothesis,mean,H1,,,0.1,0.09,0.11,,,0.001,0.001,10,True\n"
            "hypothesis,mean,H2,,,0.07,0.05,0.09,,,0.001,0.001,10,True\n", encoding="utf8")
        (sg / "summary.csv").write_text(
            head + "method,mean,SYN-CLS,0.25,0.27,,,,,,,,,\n"
            "hypothesis,mean,V1,,,0.06,0.05,0.07,,,0.001,,10,True\n", encoding="utf8")
        (old / "selected.json").write_text("{}", encoding="utf8")
        (sg / "selected.json").write_text("{}", encoding="utf8")
        (old / "PARTIAL.md").write_text("## 结论\n- old partial\n## x\n", encoding="utf8")
        (sg / "SERVER_GEN.md").write_text("## 结论\n- old v1\n## x\n", encoding="utf8")
    monkeypatch.setattr(S, "WEIGHTS", {"w.safetensors": X.file_sha(base / "snap" / "w.safetensors")})

    seen, llms = [], []

    def llm_fn():
        llms.append(FakePhi(seen))
        return llms[-1]

    return SimpleNamespace(out=new, old=old, sg=sg, snap=base / "snap", seen=seen, llms=llms,
                           run=lambda: S.pipeline(0, llm_fn=llm_fn, encoder=fake_encoder))


def snapshot_of(*paths):
    out = {}
    for path in paths:
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for p in files:
            out[str(p)] = (p.stat().st_size, p.stat().st_mtime_ns)
    return out


def arrays(folder):
    return {p.name: dict(np.load(p)) for p in sorted(folder.glob("preds/*.npz"))}


def test_no_judging_before_freezing(monkeypatch, tmp_path):
    w = world(monkeypatch, tmp_path)
    for name in ("preds/judge_lt_p1_FED-S_m4_f0_r0.npz", "llm/lt_p2_ZERO.npz"):
        path = w.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        with pytest.raises(AssertionError, match="before freezing"):
            w.run()
        with pytest.raises(AssertionError, match="before freezing"):
            S.freeze({})
        path.unlink()
    assert not (w.out / "selected.json").exists() and not w.llms
    with pytest.raises(AssertionError, match="frozen"):
        S.llm_judge(lambda: pytest.fail("loaded"))


def test_end_to_end_and_old_outputs_untouched(monkeypatch, tmp_path):
    real_old = (ROOT / "results_partial", ROOT / "results_server_gen",
                ROOT / "data" / "llm_cache.sqlite", ROOT / "data" / "emb_cache.sqlite")
    before_real = snapshot_of(*real_old)
    w = world(monkeypatch, tmp_path / "a")
    before_fake = snapshot_of(w.old, w.sg)
    old_globals = (C.OUT, C.log, G.log)
    order = []
    for module in (P, G):
        real = module.run_job
        monkeypatch.setattr(module, "run_job", lambda job, real=real: order.append(
            (Path(job["path"]).name, (S.OUT / "selected.json").exists())) or real(job))
    w.run()
    assert (C.OUT, C.log, G.log) == old_globals

    # LLM calls on lt_dev before the freeze, on the judging tables after it
    kinds = {frozen: {k for k, f in w.seen if f == frozen} for frozen in (False, True)}
    assert kinds[False] == {"format"} and {"label", "note:128"} <= kinds[True]
    assert all(frozen == n.startswith("judge_") for n, frozen in order)
    assert sum(n.startswith("dev_") for n, _ in order) == 2 * 2 * 2
    assert sum(n.startswith("judge_") for n, _ in order) == 2 * (5 * 5 * 2) + 2 * 2 * 2
    s = S.verify_frozen()
    assert s["partial_selected"]["FED-S"] == {"rounds": 2, "lr": 3e-3} and s["failed"] == {}
    assert {"SECOND_LLM_PLAN.md", "scripts/second_llm.py", "scripts/second_llm_report.py",
            "scripts/partial.py", "scripts/server_gen.py", "src", "lt_dev rows",
            "results_partial/tables/lt_p1.csv", "results_partial/selected.json", "llm/syn_G2_r1.json",
            "llm/examples.json", "llm/examples_raw.json", "weights/w.safetensors",
            "snapshot/config.json", "preds/dev_*"} <= set(s["hashes"])
    ex = G.read_json(S.examples_path())
    assert all(v and not v[0][0].isdigit() for v in ex.values())      # numbering removed
    log_text = (w.out / "run.log").read_text(encoding="utf8")
    assert "ALL DONE" in log_text and "F1" not in log_text

    SR.main()
    text = (w.out / "SECOND_LLM.md").read_text(encoding="utf8")
    for word in ("W1", "W2", "W3", "敏感性 CI", "Holm p", "两个大模型并列", "old partial", "old v1",
                 "FUSE − SYN-CLS", "FED-S@10 − LOCAL-S@10", "FED-S@4 − ENS-S@4", "覆盖", "伪标签",
                 "两者一致率", S.DTYPE, "格式检查", "生成数据", "开发集上的选择", "网格边缘", "局限"):
        assert word in text, word
    rows = list(csv.DictReader(open(w.out / "summary.csv", encoding="utf8")))
    hyp = [r for r in rows if r["kind"] == "hypothesis"]
    assert [r["name"] for r in hyp] == ["W1", "W2", "W3"]
    assert all(r["passed"] in ("True", "False") and r["holm_p"] for r in hyp)

    # LOCAL-S is the mean of the single models' F1, FUSE the mean of the probabilities
    preds = SR.predictions("lt_p1", s)
    assert preds["LOCAL-S@4"].shape[:2] == (2, 4) and preds["LOCAL-S@10"].shape[:2] == (2, 10)
    y = P.load_table("lt_p1")[1]
    best = s["per_prompt"][s["prompt"]]
    mine = (SR.fed_probs("lt_p1", 4, 1, 2, len(y), 3)
            + np.load(S.syn_judge_path("lt_p1", s["prompt"], 1))[f"probs{best['rounds']}"]) / 2
    assert np.array_equal(preds["FUSE"][1, 0], mine.argmax(1))

    # nothing outside the new folder was written
    assert snapshot_of(w.old, w.sg) == before_fake
    assert snapshot_of(*real_old) == before_real

    # a second run does nothing and loads no model
    want, n_llm = arrays(w.out), len(w.llms)
    w.run()
    assert len(w.llms) == n_llm and same(arrays(w.out), want)

    # changes after freezing are noticed
    for path in (w.out / "llm" / "syn_G1_r0.json", w.out / "llm" / "examples.json",
                 w.old / "tables" / "lt_p2.csv", w.old / "summary.csv", w.snap / "config.json",
                 w.out / "selected.json"):
        keep = path.read_bytes()
        path.write_bytes(keep + b" ")
        with pytest.raises(AssertionError, match="changed"):
            S.verify_frozen()
        with pytest.raises(AssertionError, match="changed"):
            SR.main()
        path.write_bytes(keep)
    S.verify_frozen()


def test_report_when_both_prompts_fail(monkeypatch, tmp_path):
    w = world(monkeypatch, tmp_path)
    monkeypatch.setattr(G, "MIN_LINES", 10 ** 6)
    w.run()
    s = S.verify_frozen()
    assert s["prompt"] is None and set(s["failed"]) == {"G1", "G2"}
    assert not list((w.out / "preds").glob("*SYN*"))
    SR.main()
    text = (w.out / "SECOND_LLM.md").read_text(encoding="utf8")
    assert "无法判定" in text and "FUSE − SYN-CLS" not in text
    rows = list(csv.DictReader(open(w.out / "summary.csv", encoding="utf8")))
    assert [r["passed"] for r in rows if r["kind"] == "hypothesis"][2] == "undetermined"
