"""Checks of scripts/server_gen.py and server_gen_report.py with a fake encoder, a fake LLM and
made-up tables. No model is run and no SYN score is computed on lt_dev / lt_p1 / lt_p2; the only
real scores recomputed are the stored FED-S@4 ones of PARTIAL."""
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
import distill as X
import partial as P
import partial_report as PR
import server_gen as G
import server_gen_report as SR
from tests.test_study import fake_encoder, fake_table

PLAN = (G.ROOT / "SERVER_GEN_PLAN.md").read_text(encoding="utf8")


class FakeLLM:
    """Stands in for src.llm.LLM inside sample_batch. Token 1 and 0 end a sequence."""

    def __init__(self, n_lines=60, max_batch=99, stop_after=None):
        self.n_lines, self.max_batch, self.stop_after = n_lines, max_batch, stop_after
        self.prompts, self.calls, self.kwargs, self.texts = [], [], None, []
        self.tok = SimpleNamespace(pad_token_id=0, batch_decode=self.decode)
        self.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[1, 0]),
                                     generate=self.generate)

    def _encode(self, prompts):
        self.batch = list(prompts)
        return {"input_ids": torch.zeros((len(prompts), 2), dtype=torch.long)}

    def generate(self, input_ids, **kw):
        n = len(input_ids)
        if n > self.max_batch:
            raise RuntimeError("CUDA out of memory")
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise KeyboardInterrupt
        self.calls.append((torch.initial_seed(), n))
        self.prompts += self.batch
        self.kwargs = kw
        new = []
        for i, prompt in enumerate(self.batch):
            cls = prompt.split('"')[1]
            picks = torch.randint(0, 5000, (self.n_lines,)).tolist()
            self.texts.append("\n".join(f"{j + 1}. {cls} shop {k}" for j, k in enumerate(picks)))
            new.append([100 + len(self.texts) - 1, 1 if i % 4 else 5])     # every 4th is cut off
        return torch.cat([input_ids, torch.tensor(new)], dim=1)

    def decode(self, new, skip_special_tokens):
        assert skip_special_tokens
        return [self.texts[row[0] - 100] for row in new.tolist()]


# ------------------------------------------------------------------ plan, prompts, seeds
def test_plan_hash_and_prompts():
    G.check_plan()
    assert X.file_sha(G.ROOT / "SERVER_GEN_PLAN.md") == G.PLAN_SHA
    assert list(G.PROMPTS) == ["G1", "G2"]
    assert G.PROMPTS["G1"] == P.EXAMPLE_PROMPT
    for text in G.PROMPTS.values():
        assert "`" + text.replace("{}", "{类别名}") + "`" in PLAN
    assert (G.N_CALLS, G.KEEP, G.MIN_LINES, G.MAX_NEW) == (10, 200, 30, 768)
    assert (G.TEMPERATURE, G.TOP_P, G.TOP_K) == (0.8, 0.95, 0)
    assert G.ROUNDS == (5, 20, 50, 100, 200) and G.LRS == (1e-3, 3e-3) and G.REPS == tuple(range(5))


def test_seeds_are_distinct():
    seeds = [G.gen_seed(p, r, c) for p in G.PROMPTS for r in G.REPS for c in range(G.N_CALLS)]
    assert len(set(seeds)) == len(seeds) == 100
    assert G.gen_seed("G1", 0, 0) == 8000 and G.gen_seed("G2", 4, 9) == 9409


# ------------------------------------------------------------------ cleaning
def test_cleaning_rules():
    text = ("  1. ALDI 12 \n2) TESCO\n- SHELL\n* BP\n• LIDL\n\n   \n7-ELEVEN 991\n76 GAS\n"
            "3.50 COFFEE\n-REFUND\n10.  [debit] A")
    want = ["ALDI 12", "TESCO", "SHELL", "BP", "LIDL", "7-ELEVEN 991", "76 GAS", "3.50 COFFEE",
            "-REFUND", "[debit] A"]
    assert G.clean_lines(text, True) == want
    assert G.clean_lines(text, False) == want[:-1]
    assert G.clean_lines("a\nb\n\n", False) == ["a"]
    assert G.clean_lines("only one", False) == []


def test_dedup_and_first_200():
    def raw(*lines, ended=True):
        return {"outputs": [{"class": "A", "text": "\n".join(lines), "ended": ended},
                            {"class": "B", "text": "Shop", "ended": True}]}

    data, counts = G.build_syn([raw("Shop", "SHOP", "x", "cut", ended=False), raw("x", "y")],
                               ["A", "B"])
    assert data == {"A": ["Shop", "x", "y"], "B": ["Shop"]}          # same text in two classes kept
    assert counts["A"] == dict(before=5, unique=3, kept=3)
    data, counts = G.build_syn([raw(*[f"s{i}" for i in range(150)]),
                                raw(*[f"s{i}" for i in range(100, 260)])], ["A", "B"])
    assert data["A"] == [f"s{i}" for i in range(200)]
    assert counts["A"] == dict(before=310, unique=260, kept=200)


def test_fewer_than_30_stops(monkeypatch, tmp_path):
    monkeypatch.setattr(G, "OUT", tmp_path)
    monkeypatch.setattr(G, "N_CALLS", 1)
    with pytest.raises(RuntimeError, match="fewer than 30"):
        G.generate(["Pets", "Toys"], lambda: FakeLLM(n_lines=29))
    assert not list((tmp_path / "llm").glob("syn_*"))
    with pytest.raises(RuntimeError, match="fewer than 30"):          # again from the stored raw
        G.generate(["Pets", "Toys"], lambda: FakeLLM(n_lines=29))


# ------------------------------------------------------------------ sampling
def test_sampling_arguments_eos_and_oom_split(monkeypatch, tmp_path):
    monkeypatch.setattr(G, "OUT", tmp_path)
    assert list(inspect.signature(G.sample_batch).parameters) == ["llm", "prompt", "classes", "seed"]
    assert list(inspect.signature(G.generate).parameters) == ["classes", "llm_fn"]
    classes = [f"C{i}" for i in range(16)]
    llm = FakeLLM()
    out, batches = G.sample_batch(llm, "G2", classes, 9001)
    assert batches == [16] and llm.calls == [(9001, 16)]
    assert llm.prompts == [G.PROMPTS["G2"].format(c) for c in classes]     # nothing but names
    assert llm.kwargs == dict(do_sample=True, temperature=0.8, top_p=0.95, top_k=0,
                              max_new_tokens=768, pad_token_id=0)
    assert [o["ended"] for o in out] == [bool(i % 4) for i in range(16)]
    llm = FakeLLM(max_batch=8)
    out2, batches = G.sample_batch(llm, "G2", classes, 9001)
    assert batches == [8, 8] and llm.calls == [(9001, 8), (9001, 8)]
    assert [o["class"] for o in out2] == classes
    assert "out of memory" in (tmp_path / "run.log").read_text(encoding="utf8")
    with pytest.raises(RuntimeError):
        G.sample_batch(FakeLLM(max_batch=0), "G1", ["A"], 1)


def test_generation_resumes(monkeypatch, tmp_path):
    for name, value in (("N_CALLS", 3), ("REPS", (0, 1))):
        monkeypatch.setattr(G, name, value)
    monkeypatch.setattr(G, "OUT", tmp_path / "a")
    full = FakeLLM()
    G.generate(["Pets", "Toys"], lambda: full)
    assert [s for s, _ in full.calls] == [G.gen_seed(p, r, c) for p in G.PROMPTS for r in (0, 1)
                                          for c in range(3)]
    monkeypatch.setattr(G, "OUT", tmp_path / "b")
    with pytest.raises(KeyboardInterrupt):
        G.generate(["Pets", "Toys"], lambda: FakeLLM(stop_after=5))
    rest = FakeLLM()
    G.generate(["Pets", "Toys"], lambda: rest)
    assert len(rest.calls) == 12 - 5
    files = lambda d: {p.name: p.read_bytes() for p in (tmp_path / d / "llm").glob("*.json")}
    assert files("a") == files("b")
    G.generate(["Pets", "Toys"], lambda: pytest.fail("nothing left to generate"))


# ------------------------------------------------------------------ selection
def test_selection_ties():
    row = lambda prompt, lr, rounds, f1: dict(prompt=prompt, lr=lr, rounds=rounds, f1=f1)
    rows = [row("G1", 1e-3, 100, .5), row("G1", 3e-3, 50, .5), row("G2", 1e-3, 50, .5),
            row("G1", 1e-3, 50, .5 - 1e-14), row("G1", 1e-3, 5, .4)]
    assert G.pick_setting(rows) == rows[3]          # fewer rounds, smaller lr, G1
    assert G.pick_setting(rows[:3]) == rows[2]      # smaller lr before the prompt
    assert G.pick_setting(rows[:2]) == rows[1]
    assert G.pick_setting(rows + [row("G2", 3e-3, 200, .6)])["f1"] == .6


def test_three_conclusion_branches():
    good = dict(diff=.03, lo=.01, hi=.05, p=.01, per=[.02, .04], positive=8)
    assert SR.verdict(good) == ([], "pass")
    worse = dict(diff=-.05, lo=-.08, hi=-.02, p=.01, per=[-.04, -.06], positive=0)
    assert SR.verdict(worse)[1] == "server"
    assert SR.verdict(dict(worse, hi=0.0))[1] == "none"
    for change in (dict(diff=.0199), dict(lo=0.0), dict(p=.05), dict(per=[0.0, .05]),
                   dict(positive=7)):
        failed, branch = SR.verdict(dict(good, **change))
        assert len(failed) == 1 and branch == "none" and "Holm" not in failed[0], change
    assert "也好过服务器生成数据" in SR.RULES["pass"] and "没有必要" in SR.RULES["server"]
    assert "不得说联邦训练必要" in SR.RULES["none"]


# ------------------------------------------------------------------ fake world and end to end
JUDGE_CLASSES = ("Class0", "Class1", "Class2")          # a subset, as 14 of the 16


def world(monkeypatch, out):
    """Fake tables, fake PARTIAL results, small grid; everything under `out`."""
    sg, old = out / "server_gen", out / "partial"
    for name, value in (("OUT", sg), ("ROUNDS", (1, 2)), ("REPS", (0, 1)), ("N_CALLS", 2),
                        ("KEEP", 50)):
        monkeypatch.setattr(G, name, value)
    monkeypatch.setattr(P, "OUT", old)
    monkeypatch.setattr(P, "REPS", (0, 1))
    monkeypatch.setattr(PR, "N_RESAMPLE", 100)
    monkeypatch.setattr(G.C, "check_sha", lambda: "x")

    def forbidden(*a, **k):
        raise AssertionError("the logs of partial / distill must not be used")

    monkeypatch.setattr(P, "log", forbidden)
    monkeypatch.setattr(X, "log", forbidden)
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

    ps = {"selected": {"FED-S": {"rounds": 3, "lr": 1e-3}}}
    if not old.exists():
        (old / "tables").mkdir(parents=True)
        (old / "preds").mkdir()
        (old / "selected.json").write_text(json.dumps(ps), encoding="utf8")
        (old / "summary.csv").write_text("kind\n", encoding="utf8")
        rng = np.random.default_rng(3)
        for name in P.JUDGE:
            tables[name].to_csv(old / "tables" / f"{name}.csv", index=False)
            n = len(tables[name])
            for f in range(P.N_FOLDS):
                for r in (0, 1):
                    idx = np.arange(f, n, P.N_FOLDS)
                    X.save_npz(P.judge_path(name, "FED-S", 4, f, r), idx=idx,
                               probs3=rng.dirichlet(np.ones(3), len(idx)))

    def fake_partial(name, ps_):
        classes, y, _, _ = fake_load(name)
        rng = np.random.default_rng(len(y))
        res = {m: rng.integers(0, 3, (2, 4 if m == "LOCAL-S@4" else 1, len(y)))
               for m in SR.PARTIAL_METHODS}
        res["FED-S@4"] = np.stack([SR.fed_probs(name, ps_, r, len(y), 3).argmax(-1)[None]
                                   for r in (0, 1)])
        return res

    monkeypatch.setattr(SR, "partial_frozen", lambda: ps)
    monkeypatch.setattr(SR, "partial_predictions", fake_partial)
    llm = FakeLLM()
    return SimpleNamespace(out=sg, old=old, llm=llm, tables=tables,
                           run=lambda **k: G.pipeline(0, llm_fn=lambda: llm, encoder=fake_encoder))


def arrays(folder):
    return {p.name: dict(np.load(p)) for p in sorted(folder.glob("preds/*.npz"))}


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k][x], b[k][x]) for k in a for x in a[k])


def test_training_jobs_hold_no_real_label(monkeypatch, tmp_path):
    w = world(monkeypatch, tmp_path)
    G.generate(P.load_table(P.DEV)[0], lambda: w.llm)
    assert all(p.split('"')[1] in P.load_table(P.DEV)[0] for p in w.llm.prompts)
    per = {p: dict(lr=1e-3, rounds=2) for p in G.PROMPTS}

    def both():
        return G.dev_jobs(fake_encoder), G.judge_jobs(fake_encoder, per)

    dev, judge = both()
    assert len(dev) == 2 * 2 * 2 and len(judge) == 2 * 2 * 2
    assert all(set(j) == {"X", "y", "X_test", "C", "seed", "lr", "snapshots", "path"}
               for j in dev + judge)
    assert {j["seed"] for j in dev} == {7600, 7601}
    for j in judge:     # only the classes of the table, labelled in its order
        data = G.read_json(G.syn_path(Path(j["path"]).stem.split("_")[3], j["seed"] - 7600))
        assert j["C"] == 3 and j["y"].tolist() == [i for i, c in enumerate(JUDGE_CLASSES)
                                                   for _ in data[c]]
        assert len(j["X"]) == len(j["y"])
    # other real labels (same class names): nothing in any job changes
    for t in w.tables.values():
        t["label"] = np.roll(t["label"].to_numpy(), 7)
    for before, after in zip((dev, judge), both()):
        for a, b in zip(before, after):
            assert np.array_equal(a["y"], b["y"]) and np.array_equal(a["X"], b["X"])
            assert np.array_equal(a["X_test"], b["X_test"])


def test_no_freeze_with_judging_files(monkeypatch, tmp_path):
    w = world(monkeypatch, tmp_path)
    path = w.out / "preds" / "judge_lt_p1_G1_r0.npz"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    with pytest.raises(AssertionError, match="before freezing"):
        w.run()
    with pytest.raises(AssertionError, match="before freezing"):
        G.freeze({})
    assert not (w.out / "selected.json").exists() and not w.llm.calls


def test_end_to_end_resume_hashes_and_report(monkeypatch, tmp_path):
    w = world(monkeypatch, tmp_path / "a")
    real, order = G.run_job, []
    monkeypatch.setattr(G, "run_job", lambda job: order.append(
        (Path(job["path"]).name, (G.OUT / "selected.json").exists())) or real(job))
    w.run()
    monkeypatch.setattr(G, "run_job", real)
    assert len(order) == 16 and all(frozen == n.startswith("judge_") for n, frozen in order)
    s = G.verify_frozen()
    assert len(s["dev_scores"]) == 2 * 2 * 2 and set(s["per_prompt"]) == {"G1", "G2"}
    assert {"SERVER_GEN_PLAN.md", "scripts/server_gen.py", "scripts/server_gen_report.py",
            "scripts/partial.py", "src", "results_partial/summary.csv",
            "results_partial/preds/judge_*", "results_partial/tables/lt_p1.csv",
            "llm/syn_G2_r1.json"} <= set(s["hashes"])
    assert "ALL DONE" in (w.out / "run.log").read_text(encoding="utf8")

    SR.main()
    text = (w.out / "SERVER_GEN.md").read_text(encoding="utf8")
    for word in ("V1", "敏感性 CI", "FUSE − SYN-CLS", "FUSE − FED-S@4", "SYN-CLS − EMB-ZS",
                 "SYN-CLS − LOCAL-S@4", "FED-S@2 − SYN-CLS", "覆盖", "U 客户端视角", "生成数据",
                 "服务器调用", "开发集上的选择", "局限", "SUP-S"):
        assert word in text, word
    rows = list(csv.DictReader(open(w.out / "summary.csv", encoding="utf8")))
    hyp = [r for r in rows if r["kind"] == "hypothesis"]
    assert len(hyp) == 1 and hyp[0]["name"] == "V1" and hyp[0]["passed"] in ("True", "False")
    assert all(hyp[0][k] != "" for k in ("diff", "ci_lo", "ci_hi", "p", "positive"))
    assert len([r for r in rows if r["kind"].startswith("method_rep")]) == 2 * len(SR.SHOWN) * 2

    # FUSE is the mean of the two probability arrays
    ps = SR.partial_frozen()
    preds = SR.predictions("lt_p1", ps, s)
    y = P.load_table("lt_p1")[1]
    rounds = s["per_prompt"][s["prompt"]]["rounds"]
    mine = (SR.fed_probs("lt_p1", ps, 1, len(y), 3)
            + np.load(G.judge_path("lt_p1", s["prompt"], 1))[f"probs{rounds}"]) / 2
    assert np.array_equal(preds["FUSE"][1, 0], mine.argmax(1))

    # interrupted in the dev and in the judging stage, then resumed: same files
    want = arrays(w.out)
    w = world(monkeypatch, tmp_path / "b")
    for limit in (3, 8):
        done = []

        def stopping(job, limit=limit):
            if len(done) == limit:
                raise KeyboardInterrupt
            done.append(1)
            return real(job)

        monkeypatch.setattr(G, "run_job", stopping)
        with pytest.raises(KeyboardInterrupt):
            w.run()
    monkeypatch.setattr(G, "run_job", real)
    w.run()
    assert same(arrays(w.out), want)
    calls = len(w.llm.calls)
    w.run()
    assert same(arrays(w.out), want) and len(w.llm.calls) == calls

    # every kind of change after freezing is noticed, before judging and by the report
    pred = next((w.old / "preds").glob("judge_*"))
    for path in (w.out / "llm" / "syn_G1_r0.json", pred, w.old / "summary.csv",
                 w.old / "tables" / "lt_p2.csv", w.out / "selected.json"):
        keep = path.read_bytes()
        path.write_bytes(keep + b" ")
        with pytest.raises(AssertionError, match="changed"):
            G.verify_frozen()
        with pytest.raises(AssertionError, match="changed"):
            w.run()
        with pytest.raises(AssertionError, match="changed"):
            SR.main()
        path.write_bytes(keep)
    G.verify_frozen()


def test_spawned_workers(monkeypatch, tmp_path):
    """The real process pool: same results as in-process."""
    monkeypatch.setattr(G, "OUT", tmp_path)
    rng = np.random.default_rng(0)
    x = fake_encoder([f"s{i}" for i in range(40)])
    feats = G.fl.build_features(x, np.zeros(40), np.zeros(40))
    jobs = [G.job_of((feats, rng.integers(0, 3, 40)), feats, 3, 0, 1e-3, (2,), tmp_path / f"w{i}.npz")
            for i in range(2)]
    jobs[1]["y"] = jobs[0]["y"]
    G.run_jobs(jobs, 2)
    a, b = (np.load(j["path"])["probs2"] for j in jobs)
    assert np.array_equal(a, b)
    G.run_job(dict(jobs[0], path=str(tmp_path / "here.npz")))
    assert np.allclose(a, np.load(tmp_path / "here.npz")["probs2"], atol=1e-4)


# ------------------------------------------------------------------ stored FED-S of PARTIAL
def test_stored_fed_s_matches_partial_summary():
    ps = json.loads((P.OUT / "selected.json").read_text(encoding="utf8"))
    rows = csv.DictReader(open(P.OUT / "summary.csv", encoding="utf8"))
    want = {(r["table"], r["kind"]): float(r["macro_f1"]) for r in rows
            if r["name"] == "FED-S@4" and r["kind"].startswith("method_rep")}
    assert len(want) == 10
    for name in P.JUDGE:
        classes, y, _, _ = P.load_table(name)
        for r in G.REPS:
            probs = SR.fed_probs(name, ps, r, len(y), len(classes))
            got = PR.f1_per_rep(y, probs.argmax(-1)[None, None], len(classes))[0]
            assert abs(got - want[name, f"method_rep{r}"]) < 1e-12
