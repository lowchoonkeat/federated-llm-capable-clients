"""Checks of scripts/partial.py and partial_report.py on made-up data. Nothing here runs a model
or computes a score on lt_dev / lt_p1 / lt_p2; the real p tables are only built, counted and
checked for group overlap."""
import inspect
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import distill as X
import distill_report as R
import partial as P
import partial_report as PR
from src import data as D
from src import fl
from src.llm import class_help
from tests.test_study import fake_encoder, fake_table


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return np.array_equal(a, b)


@pytest.fixture(scope="module")
def cell():
    """One made-up (fold, repetition): features, clients, three sets of labels."""
    t = fake_table(300)
    classes = tuple(sorted(t["label"].unique()))
    y = t["label"].map({c: i for i, c in enumerate(classes)}).to_numpy(np.int64)
    Xf = fl.build_features(fake_encoder(list(t["text"])), np.zeros(len(y)), np.zeros(len(y)))
    groups = np.array([s.rsplit(" ", 1)[0] for s in t["text"]])
    folds = X.make_folds(y, groups, 5202)
    tr, te, parts, oracle = P.split_of(y, groups, folds, 0, 0)
    rng = np.random.default_rng(5)
    truth = oracle.train_labels_for_sup()
    cot = np.where(rng.random(len(tr)) < .8, truth, rng.integers(0, 4, len(tr)))
    small = rng.integers(0, 4, len(tr))
    return dict(X=Xf[tr], Xt=Xf[te], parts=parts, cot=cot, truth=truth, small=small, C=4, rows=tr)


def job_of(cell, method, S, **change):
    c = dict(cell, **change)
    return P.cell_jobs(method=method, m=len(S), Xtr=c["X"], parts=c["parts"], S=S, cot=c["cot"],
                       truth=c["truth"], small=c["small"], rows=c["rows"])


def train(job, cell, tmp_path, name="j", snapshots=(3,), lr=3e-3, tau=0.0, warmup=1):
    job = dict(job, X_test=cell["Xt"], C=cell["C"], seed=7300, lr=lr, tau=tau, snapshots=snapshots,
               warmup=warmup, log_every=1, idx=np.arange(len(cell["Xt"])),
               path=str(tmp_path / f"{name}.npz"))
    P.run_job(job)
    return dict(np.load(tmp_path / f"{name}.npz"))


# ------------------------------------------------------------------ 1: U's labels
def test_unlabelled_training_path_gets_no_labels(cell, tmp_path):
    S = [2, 5, 11, 17]
    u_rows = np.concatenate([p for k, p in enumerate(cell["parts"]) if k not in S])
    other = {k: cell[k].copy() for k in ("cot", "truth", "small")}
    for k in other:
        other[k][u_rows] = (other[k][u_rows] + 1) % 4
    for method in ("FED-S", "LOCAL-S", "CEN-S", "SUP-S", "FED-SEMI"):
        assert same(job_of(cell, method, S), job_of(cell, method, S, **other)), method
    # FED-MIX: U learns from the small model only
    assert same(job_of(cell, "FED-MIX", S),
                job_of(cell, "FED-MIX", S, cot=other["cot"], truth=other["truth"]))
    assert not same(job_of(cell, "FED-MIX", S), job_of(cell, "FED-MIX", S, small=other["small"]))
    job = job_of(cell, "FED-SEMI", S)
    assert all(len(u) == 2 for u in job["unlabelled"])          # (client, features)
    assert [u[0] for u in job["unlabelled"]] == [k for k in range(20) if k not in S]
    assert list(inspect.signature(P.train_semi).parameters) == [
        "labelled", "unlabelled", "X_test", "n_classes", "seed", "lr", "tau", "snapshots",
        "warmup", "log_every"]
    # the other direction: a label of an S client does change its job
    s_row = cell["parts"][2][0]
    cot = cell["cot"].copy()
    cot[s_row] = (cot[s_row] + 1) % 4
    assert not same(job_of(cell, "FED-SEMI", S), job_of(cell, "FED-SEMI", S, cot=cot))


# ------------------------------------------------------------------ 2: nested S
def test_s_draws_nested_and_as_specified():
    for name, f, r in itertools.product(P.TABLE_NO, range(5), range(5)):
        perm = np.random.default_rng([7400, P.TABLE_NO[name], f, r]).permutation(20)
        sets = {m: set(P.draw_s(name, f, r, m).tolist()) for m in (20, 10, 4, 2)}
        assert sets[2] <= sets[4] <= sets[10] <= sets[20] == set(range(20))
        for m in sets:
            assert sets[m] == set(perm[:m].tolist())
    assert any(not np.array_equal(P.draw_s("lt_p1", f, 0, 4), P.draw_s("lt_p2", f, 0, 4))
               for f in range(5))


# ------------------------------------------------------------------ 3: new tables
def test_p_tables_counts_and_no_group_overlap():
    tables = P.build_p_tables()
    P.check_disjoint(tables)
    assert set(P.old_groups()) == {"d2", "lt_dev", "lt_j1", "lt_j2", "lt_k1", "lt_k2"}
    assert {n: len(t) for n, t in tables.items()} == P.P_ROWS
    for t in tables.values():
        assert t["label"].nunique() == 14
        assert not {"Fees", "Mortgage", "Rent"} & set(t["label"])
        assert (t["group"] == [D.normalize(x, drop_digit_tokens=True) for x in t["text"]]).all()
        assert (t.groupby("group")["label"].nunique() == 1).all()
        assert max(t["label"].value_counts()) <= 1000


# ------------------------------------------------------------------ 4: m = 20
def test_fed_s_with_all_clients_equals_fed_train(cell, tmp_path):
    got = train(job_of(cell, "FED-S", P.draw_s("lt_p1", 0, 0, 20)), cell, tmp_path,
                snapshots=(2, 3))
    want = X.train_method("FED-COT", cell["X"], cell["cot"], cell["parts"], cell["Xt"], 4,
                          seed=7300, lr=3e-3, snapshots=(2, 3))
    for r in (2, 3):
        assert np.array_equal(got[f"probs{r}"], want[r].astype(np.float32))


def test_original_client_numbers_and_local(cell, tmp_path):
    S = [3, 9]
    got = train(job_of(cell, "LOCAL-S", S), cell, tmp_path)
    assert got["client"].tolist() == S and got["probs3"].shape == (2, len(cell["Xt"]), 4)
    for u, k in enumerate(S):
        ix = cell["parts"][k]
        alone = X.fed_train(cell["X"][ix], cell["cot"][ix], [np.arange(len(ix))], cell["Xt"], 4,
                            ids_k=[k], seed=7300, lr=3e-3, snapshots=(3,))[3]
        assert np.array_equal(got["probs3"][u], alone.astype(np.float32))


# ------------------------------------------------------------------ 5: FED-SEMI
def test_semi_weight_cap():
    w = P.semi_coefficients([10, 30], [100, 60])
    assert np.isclose(w[2:].sum(), .5) and np.isclose(w[:2].sum(), .5)
    assert np.isclose(w[0] / w[1], 1 / 3) and np.isclose(w[2] / w[3], 100 / 60)
    w = P.semi_coefficients([30, 10], [5, 15])
    assert np.allclose(w, np.array([30, 10, 5, 15]) / 60)       # below the cap: untouched
    assert np.allclose(P.semi_coefficients([2, 2], [4]), [.25, .25, .5])
    assert np.allclose(P.semi_coefficients([1, 3], []), [.25, .75])


def test_semi_uses_cap_warmup_and_threshold(cell, tmp_path, monkeypatch):
    S = [2, 5]
    n_s = sum(len(cell["parts"][k]) for k in S)
    n_u = len(cell["X"]) - n_s
    assert n_u > n_s
    used = []
    real = fl.weighted_average
    monkeypatch.setattr(fl, "weighted_average",
                        lambda states, coef: used.append(np.asarray(coef)) or real(states, coef))
    got = train(job_of(cell, "FED-SEMI", S), cell, tmp_path, tau=0.0, warmup=1, snapshots=(2, 3))
    assert [len(c) for c in used] == [2, 20, 20]                # round 1: S only
    for c in used[1:]:
        assert np.isclose(c[2:].sum(), .5) and np.isclose(c.sum(), 1)
    assert got["semi_rounds"].tolist() == [2, 3] and got["semi_keep"].all()
    assert got["semi_keep"].shape == got["semi_label"].shape == (2, n_u)
    assert len(got["semi_row"]) == n_u and got["semi_kept"].shape == (2, 18)
    assert np.array_equal(got["semi_kept"][0], got["u_size"])
    monkeypatch.undo()
    fed = train(job_of(cell, "FED-S", S), cell, tmp_path, "fed", snapshots=(2, 3))
    none = train(job_of(cell, "FED-SEMI", S), cell, tmp_path, "none", tau=1.01, snapshots=(2, 3))
    late = train(job_of(cell, "FED-SEMI", S), cell, tmp_path, "late", warmup=3, snapshots=(2, 3))
    for r in (2, 3):        # nothing kept, or still warming up: identical to FED-S
        assert np.array_equal(none[f"probs{r}"], fed[f"probs{r}"])
        assert np.array_equal(late[f"probs{r}"], fed[f"probs{r}"])
    assert not np.array_equal(got["probs3"], fed["probs3"])
    assert not none["semi_keep"].any() and len(late["semi_rounds"]) == 0


def test_semi_keeps_only_confident_labels_of_the_received_model(cell):
    S = [2, 5]
    job = job_of(cell, "FED-SEMI", S)
    kw = dict(seed=7300, lr=3e-3, log_every=1)
    first = P.train_semi(job["clients"], job["unlabelled"], np.concatenate(
        [u[1] for u in job["unlabelled"]]), 4, tau=.3, snapshots=(1,), warmup=1, **kw)[0][1]
    _, rec = P.train_semi(job["clients"], job["unlabelled"], cell["Xt"], 4, tau=.3,
                          snapshots=(2,), warmup=1, **kw)
    assert np.array_equal(rec["semi_keep"][0], first.astype(np.float32).max(1) >= np.float32(.3))
    assert np.array_equal(rec["semi_label"][0], first.argmax(1))


# ------------------------------------------------------------------ 6: EMB-ZS
def test_class_vectors_use_no_transaction_data():
    assert list(inspect.signature(P.class_vectors).parameters) == ["variant", "classes", "encoder",
                                                                   "examples"]
    seen = []

    def enc(texts):
        seen.append(list(texts))
        return fake_encoder(texts)

    classes = ("Groceries", "Personal Care")
    examples = {c: [f"{c} example {i}" for i in range(3)] for c in classes}
    for v, want in (("a", [list(classes)]),
                    ("b", [[f"{c}: {class_help(c)}" for c in classes]]),
                    ("c", [examples[c] for c in classes])):
        seen.clear()
        vec = P.class_vectors(v, classes, enc, examples)
        assert seen == want and vec.shape == (2, 384)
        assert np.allclose(np.linalg.norm(vec, axis=1), 1)
    mean = fake_encoder(examples["Groceries"]).astype(np.float64).mean(0)
    assert np.allclose(vec[0], mean / np.linalg.norm(mean))
    assert P.example_lines("a\n\n  b \n\n") == ["a", "b"]
    assert P.EXAMPLE_PROMPT.format("Travel") == (
        'List 30 different example bank transaction descriptions for the category "Travel". '
        "One per line, no numbering.")


# ------------------------------------------------------------------ selection and rules
def test_selection_ties():
    row = lambda lr, rounds, tau, f1: dict(lr=lr, rounds=rounds, tau=tau, f1=f1)
    rows = [row(1e-3, 100, .9, .5), row(3e-3, 50, .9, .5), row(1e-3, 50, .7, .5),
            row(1e-3, 50, .9, .5), row(1e-3, 20, .9, .4)]
    assert P.pick_setting(rows) == rows[3]          # fewer rounds, smaller lr, larger tau
    assert P.pick_setting(rows[:3]) == rows[2]
    assert P.pick_setting(rows + [row(3e-3, 200, .7, .6)])["f1"] == .6
    var = [dict(variant=v, f1=.5) for v in ("c", "b", "a")]
    assert P.pick_variant(var)["variant"] == "a"
    assert P.pick_variant(var[:2])["variant"] == "b"
    assert len([r for r in P.dev_runs() if r[0] == "FED-S"]) * len(P.ROUNDS) == 8
    assert len([r for r in P.dev_runs() if r[0] == "FED-SEMI"]) * len(P.SEMI_ROUNDS) == 12
    assert {r[1] for r in P.dev_runs()} == {4}


def test_decision_conditions():
    good = dict(diff=.02, lo=.001, holm_p=.049, per_table=[.01, .03], positive=8)
    assert PR.passes(**good) == []
    for change in (dict(diff=.0199), dict(lo=0.0), dict(holm_p=.05), dict(per_table=[0.0, .05]),
                   dict(positive=7)):
        assert len(PR.passes(**dict(good, **change))) == 1, change
    assert len(PR.passes(.0, -.1, 1.0, [-.1, -.1], 0)) == 5


def test_conclusions_cover_every_combination():
    big = dict(diff=.05, lo=.03, hi=.07)
    none = dict(diff=-.01, lo=-.03, hi=.01)
    for h1, h2, h3 in itertools.product([True, False], repeat=3):
        text = "\n".join(PR.conclusions(dict(H1=h1, H2=h2, H3=h3), big, none, "FED-S@4"))
        assert ("更好的模型。" in text) == (h1 and h2)
        assert ("此方向不成立" in text) == (not (h1 and h2))
        assert ("额外帮助" in text) == h3 and ("不得推荐 FED-SEMI" in text) == (not h3)
        assert "只能说" not in text and "不触发" in text
    ok = dict(H1=True, H2=True, H3=True)
    for ens in (dict(diff=.009, lo=.001, hi=.02), dict(diff=.02, lo=-.001, hi=.04), none):
        assert "不能说需要多轮联邦训练" in "".join(PR.conclusions(ok, ens, none, "x"))
        assert "不能说需要" not in "".join(PR.conclusions(dict(ok, H1=False), ens, none, "x"))
    assert "让弱设备运行小模型更好" in "".join(PR.conclusions(ok, big, big, "FED-SEMI@4"))


# ------------------------------------------------------------------ statistics
def test_permutation_small_example():
    """Two groups, a always right, b always wrong: of the four swap patterns only 'none' and
    'both' reach |observed|, so p is about one half."""
    y, g = np.repeat([0, 1], 5), np.repeat(["g0", "g1"], 5)
    tables = [(y, g)]
    a, b = [np.tile(y, (1, 1, 1))], [np.tile(1 - y, (1, 1, 1))]
    p = R.permutation_p(tables, a, b, R.swaps(tables, 20000, 7501), 2)
    assert abs(p - .5) < .02
    assert R.permutation_p(tables, a, a, R.swaps(tables, 200, 7501), 2) == 1.0


def test_bootstrap_and_sensitivity():
    rng = np.random.default_rng(1)
    gcls = np.arange(40) % 3
    gid = np.concatenate([np.arange(40), rng.integers(0, 40, 200)])
    y, g = gcls[gid], np.array([f"g{i:02d}" for i in gid])
    noisy = lambda p, u: np.where(rng.random((3, u, len(y))) < p, y, rng.integers(0, 3, len(y)))
    tables, a, b = [(y, g)], [noisy(.7, 1)], [noisy(.5, 4)]
    W = R.resamples(tables, 50, 7500)
    boot = R.bootstrap_diff(tables, a, b, W, 3)
    uniq = np.unique(g)
    rows = np.concatenate([np.tile(np.flatnonzero(g == u), int(m)) for u, m in zip(uniq, W[0][0])])
    f = lambda p: f1_score(y[rows], p[rows], labels=range(3), average="macro", zero_division=0)
    want = np.mean([f(p) for p in a[0][:, 0]]) - np.mean([f(p) for p in b[0].reshape(-1, len(y))])
    assert np.isclose(boot[0], want)
    for c in range(3):          # whole groups, resampled within their class
        assert (W[0][:, gcls[np.argsort([f"g{i:02d}" for i in range(40)])] == c].sum(1)
                == (gcls == c).sum()).all()
    # identical repetitions: resampling them changes nothing
    a1, b1 = [np.repeat(a[0][:1], 3, 0)], [np.repeat(b[0][:1], 3, 0)]
    assert np.allclose(PR.sensitivity(tables, a1, b1, W, 3), R.bootstrap_diff(tables, a1, b1, W, 3))
    # differing repetitions: it adds their spread
    W = R.resamples(tables, 2000, 7500)
    a2 = [np.stack([a[0][0], b[0][0][:1], a[0][0]])]
    b2 = [np.repeat(b[0][:1, :1], 3, 0)]
    assert PR.sensitivity(tables, a2, b2, W, 3).std() > R.bootstrap_diff(tables, a2, b2, W, 3).std()


def test_coverage_and_user_view():
    parts = [np.array([0, 1]), np.array([2, 3]), np.array([4])]
    assert PR.covered_classes(np.array([0, 0, 1, 1, 2]), parts, [0, 1], 3).tolist() == [True, True, False]
    y = np.array([0, 0, 1, 2])
    preds = np.array([[0, 1, 1, 0], [0, 0, 1, 2]])
    assert PR.recall_on(y, preds, y == 0) == .75
    assert np.isnan(PR.recall_on(y, preds, y == 5))
    # classes of the client: 0 (3 rows), 1 (1 row), 3 (not in the test set, dropped)
    got = PR.user_values(y, preds, np.array([0, 0, 0, 1, 3, 3]), 4)
    assert np.isclose(got, np.mean([.75 * .5 + .25 * 1, 1.0]))
    assert np.isnan(PR.user_values(y, preds, np.array([3]), 4))


# ------------------------------------------------------------------ freezing and end to end
def world(monkeypatch, out, calls=None):
    """Fake tables, encoder and LLM; small grid; everything under `out`."""
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (("OUT", out), ("ROUNDS", (1, 2)), ("SEMI_ROUNDS", (2, 3)), ("WARMUP", 1),
                        ("LOG_EVERY", 1), ("REPS", (0, 1))):
        monkeypatch.setattr(P, name, value)
    monkeypatch.setattr(PR, "N_RESAMPLE", 100)
    monkeypatch.setattr(P.C, "check_sha", lambda: "x")

    def forbidden(*a, **k):
        raise AssertionError("distill's own log / load_table must not be used")

    monkeypatch.setattr(X, "log", forbidden)
    monkeypatch.setattr(X, "load_table", forbidden)
    tables = {}
    for name in (P.DEV,) + P.JUDGE:
        t = fake_table(200).copy()
        t["text"] = [f"{name} {s}" for s in t["text"]]
        t["group"] = [s.rsplit(" ", 1)[0] for s in t["text"]]     # one class per group
        tables[name] = t

    def fake_load(name):
        t = tables[name]
        classes = tuple(sorted(t["label"].unique()))
        y = t["label"].map({c: i for i, c in enumerate(classes)}).to_numpy(np.int64)
        return classes, y, t["text"].to_numpy(object), t["group"].to_numpy(object)

    def fake_write():
        (out / "tables").mkdir(exist_ok=True)
        for n in P.JUDGE:
            tables[n].to_csv(out / "tables" / f"{n}.csv", index=False)

    def answers(n, key):
        y = fake_load(n)[1]
        p = np.random.default_rng(len(key)).dirichlet(np.ones(4) * .5, len(y))
        p[np.arange(len(y)), y] += 1
        X.save_npz(P.llm_path(n, key), probs=p / p.sum(1, keepdims=True), pred=p.argmax(1))

    def note(x):
        if calls is not None:
            calls.append((x, (out / "selected.json").exists()))

    def fake_dev():
        note("dev")
        answers(P.DEV, "COT128")
        classes = fake_load(P.DEV)[0]
        (out / "llm" / "examples.json").write_text(
            json.dumps({c: [f"{c} one", f"{c} two"] for c in classes}), encoding="utf8")

    def fake_judge():
        note("judge")
        for n in P.JUDGE:
            for key in ("ZERO", "COT128", "SMALL"):
                if not P.llm_path(n, key).exists():
                    answers(n, key)

    monkeypatch.setattr(P, "load_table", fake_load)
    monkeypatch.setattr(P, "write_tables", fake_write)
    return lambda: P.pipeline(0, llm_dev_fn=fake_dev, llm_judge_fn=fake_judge, encoder=fake_encoder)


def test_nothing_on_p_before_freezing(monkeypatch, tmp_path):
    run = world(monkeypatch, tmp_path)
    for rel in ("llm/lt_p1_ZERO.npz", "preds/judge_lt_p2_EMB-ZS.npz"):
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")
        with pytest.raises(AssertionError, match="before freezing"):
            run()
        path.unlink()


def arrays(folder):
    return {p.name: dict(np.load(p)) for p in sorted(folder.glob("preds/*.npz"))}


def test_end_to_end_resume_and_report(monkeypatch, tmp_path):
    calls = []
    run = world(monkeypatch, tmp_path / "a", calls)
    run()
    assert calls == [("dev", False), ("judge", True)]
    PR.main()
    text = (tmp_path / "a" / "PARTIAL.md").read_text(encoding="utf8")
    for word in ("H1", "H2", "H3", "敏感性 CI", "FED-S@4 − ENS-S@4", "FED-MIX − ", "次要分析 1",
                 "次要分析 2", "次要分析 3", "次要分析 4", "开发集上的选择", "LLM-SMALL", "SUP-S",
                 "EMB-ZS-c"):
        assert word in text, word
    assert (tmp_path / "a" / "summary.csv").stat().st_size > 0
    s = json.loads((tmp_path / "a" / "selected.json").read_text(encoding="utf8"))
    assert set(s["selected"]) == {"FED-S", "LOCAL-S", "CEN-S", "FED-SEMI"}
    assert len(s["dev_scores"]) == 3 * 2 * 2 + 2 * 2 * 2 and len(s["dev_emb_scores"]) == 3
    assert {"PARTIAL_PLAN.md", "scripts/partial.py", "scripts/partial_report.py", "src",
            "tables/lt_p1.csv", "tables/lt_p2.csv"} <= set(s["hashes"])
    assert "ALL DONE" in (tmp_path / "a" / "run.log").read_text(encoding="utf8")
    want = arrays(tmp_path / "a")
    assert len([n for n in want if n.startswith("dev_")]) == 5 * (2 * 3 + 4)
    assert len([n for n in want if n.startswith("judge_")]) == 2 * (5 * 2 * 11 + 1)

    # interrupted once in the dev stage and once in the judging stage, then resumed
    real = P.run_job
    run_b = world(monkeypatch, tmp_path / "b")
    for limit in (7, 90):
        done = []

        def stopping(job, limit=limit):
            if len(done) == limit:
                raise KeyboardInterrupt
            done.append(1)
            return real(job)

        monkeypatch.setattr(P, "run_job", stopping)
        with pytest.raises(KeyboardInterrupt):
            run_b()
    monkeypatch.setattr(P, "run_job", real)
    run_b()
    assert same(arrays(tmp_path / "b"), want)
    run_b()                                                     # nothing left to do
    assert same(arrays(tmp_path / "b"), want)

    (tmp_path / "b" / "selected.json").write_text("{}", encoding="utf8")
    with pytest.raises(AssertionError):
        P.verify_frozen()


def test_spawned_workers(cell, tmp_path, monkeypatch):
    """The real process pool: same results, written where the job says."""
    monkeypatch.setattr(P, "OUT", tmp_path)
    before = sorted(p.name for p in (P.ROOT / "results_distill").rglob("*"))
    jobs = [dict(job_of(cell, "FED-SEMI", [2, 5]), X_test=cell["Xt"], C=4, seed=7300, lr=1e-3,
                 tau=0.0, snapshots=(2,), warmup=1, log_every=1, idx=np.arange(len(cell["Xt"])),
                 path=str(tmp_path / f"w{i}.npz")) for i in range(2)]
    P.run_jobs(jobs, 2)
    a, b = (np.load(j["path"])["probs2"] for j in jobs)
    assert np.array_equal(a, b)
    P.run_job(dict(jobs[0], path=str(tmp_path / "here.npz")))
    assert np.allclose(a, np.load(tmp_path / "here.npz")["probs2"], atol=1e-4)
    assert before == sorted(p.name for p in (P.ROOT / "results_distill").rglob("*"))
