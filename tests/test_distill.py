import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import control_two_call_report as CR
import distill as X
import distill_report as R
from src import data as D
from src import fl
from src.methods import Config, run_method
from tests.test_study import FakeLLM, fake_encoder, fake_table


def toy_groups(seed=0, n=600, G=90, k=4):
    rng = np.random.default_rng(seed)
    gcls = np.arange(G) % k
    g = np.concatenate([np.arange(G), rng.integers(0, G, n - G)])
    return gcls[g], np.array([f"g{i:03d}" for i in g])


def test_folds_disjoint_stratified_each_row_once():
    y, g = toy_groups()
    fold = X.make_folds(y, g, 5200)
    assert np.array_equal(fold, X.make_folds(y, g, 5200))
    tested = np.zeros(len(y), int)
    for f in range(5):
        te = fold == f
        tested += te
        assert not set(g[te]) & set(g[~te])
        assert set(y[te]) == set(y)
    assert (tested == 1).all()


def test_k_tables_no_group_overlap():
    tables = X.build_k_tables()
    X.check_disjoint(tables)
    for t in tables.values():
        assert t["label"].nunique() == 15 and "Mortgage" not in set(t["label"])
        assert (t["group"] == [D.normalize(x, drop_digit_tokens=True) for x in t["text"]]).all()
        assert (t.groupby("group")["label"].nunique() == 1).all()
        assert max(t["label"].value_counts()) <= 1000


@pytest.fixture(scope="module")
def small():
    data, oracle = D.make_split(fake_table(), "d1", 100)
    parts = oracle.dirichlet_partition(5, 0.3, 100)
    rng = np.random.default_rng(3)
    y = rng.integers(0, len(data.classes), len(data.train))
    feats = [fl.build_features(fake_encoder(r.text), r.amount, r.direction)
             for r in (data.train, data.test)]
    return data, parts, y, feats[0], feats[1]


@pytest.mark.parametrize("method,central", [("FED-COT", False), ("CEN-COT", True)])
def test_loop_equals_run_method(small, method, central):
    data, parts, y, Xtr, Xte = small
    got = X.train_method(method, Xtr, y, parts, Xte, len(data.classes), seed=5301, lr=3e-3,
                         snapshots=(2, 4))
    for rounds in (2, 4):
        cfg = dataclasses.replace(Config(), true_labels=True, central=central, lr=3e-3, epochs=5)
        res = run_method(cfg, data, parts, llm=FakeLLM(), encoder=fake_encoder, seed=5301,
                         sup_labels=y, rounds=rounds)
        assert np.array_equal(got[rounds], res["probs"])


def test_local_sees_only_its_own_data(small):
    data, parts, y, Xtr, Xte = small
    C = len(data.classes)
    kw = dict(seed=5300, lr=1e-3, snapshots=(2,))
    full = X.train_method("LOCAL-COT", Xtr, y, parts, Xte, C, **kw)[2]
    assert full.shape == (len(parts), len(Xte), C)
    k = 2
    other = np.setdiff1d(np.arange(len(Xtr)), parts[k])
    X2, y2 = Xtr.copy(), y.copy()
    X2[other] = np.random.default_rng(1).random((len(other), Xtr.shape[1]), dtype=np.float32)
    y2[other] = (y2[other] + 1) % C
    changed = X.train_method("LOCAL-COT", X2, y2, parts, Xte, C, **kw)[2]
    assert np.array_equal(full[k], changed[k])
    assert not np.array_equal(full[0], changed[0])
    alone = X.fed_train(Xtr[parts[k]], y[parts[k]], [np.arange(len(parts[k]))], Xte, C, ids_k=[k],
                        **kw)[2]
    assert np.array_equal(full[k], alone)


def test_fuse_formula():
    rng = np.random.default_rng(0)
    a, b = rng.dirichlet(np.ones(4), (3, 2, 7)), rng.dirichlet(np.ones(4), 7)
    for w in X.WEIGHTS:
        p = X.fuse(a, b, w)
        want = a[1, 0] ** w * b ** (1 - w)
        assert np.allclose(p[1, 0], want / want.sum(1, keepdims=True))
        assert p.shape == a.shape and np.allclose(p.sum(-1), 1)


def test_selection_ties():
    rows = [dict(lr=3e-3, rounds=20, f1=.5), dict(lr=1e-3, rounds=50, f1=.5),
            dict(lr=1e-3, rounds=20, f1=.5), dict(lr=1e-3, rounds=100, f1=.4)]
    assert X.pick_setting(rows) == rows[2]
    assert X.pick_weight([dict(w=w, f1=.5) for w in X.WEIGHTS])["w"] == 0.5
    assert X.pick_weight([dict(w=.25, f1=.6), dict(w=.5, f1=.5), dict(w=.75, f1=.6)])["w"] == 0.25


def stat_case(units_b=1, reps=3):
    y, g = toy_groups()
    rng = np.random.default_rng(1)
    noisy = lambda p, u: np.where(rng.random((reps, u, len(y))) < p, y, rng.integers(0, 4, len(y)))
    return [(y, g)], [noisy(.7, 1)], [noisy(.5, units_b)]


def test_vectorised_scores_and_resample():
    tables, a, b = stat_case(units_b=5)
    y, g = tables[0]
    w = R.resamples(tables, n=3)
    d = R.bootstrap_diff(tables, a, b, w, 4)
    uniq = np.unique(g)
    rows = np.concatenate([np.tile(np.flatnonzero(g == u), int(m)) for u, m in zip(uniq, w[0][0])])
    f = lambda p: f1_score(y[rows], p[rows], labels=range(4), average="macro", zero_division=0)
    want = np.mean([f(p) for p in a[0].reshape(-1, len(y))]) - np.mean([f(p) for p in b[0].reshape(-1, len(y))])
    assert np.isclose(d[0], want)
    # one repetition, one unit: identical to the earlier control-experiment statistics
    tables, a, b = stat_case(reps=1)
    old = [(y, a[0][0, 0], b[0][0, 0], g)]
    assert R.permutation_p(tables, a, b, R.swaps(tables, 500, 7), 4) == CR.permutation_p(old, 500, 7, 4)
    assert np.allclose(R.bootstrap_diff(tables, a, b, R.resamples(tables, 200, 9), 4),
                       CR.bootstrap_diff(old, 200, 9, 4))


@pytest.mark.parametrize("units", [1, 5])
def test_permutation_identical_methods_p_is_one(units):
    tables, a, _ = stat_case()
    b = [np.repeat(a[0], units, axis=1)]
    assert R.permutation_p(tables, a, b, R.swaps(tables, 500), 4) == 1.0


def test_decision_rules():
    assert R.passes("H1", -0.02, -0.005, -0.015, None, [-0.01, 0.0]) == []
    assert R.passes("H1", -0.02, -0.005, -0.015, None, [-0.03, 0.02])
    assert R.passes("H2", 0.01, 0.02, 0.001, 0.01, [0.02, 0.02]) == []
    assert len(R.passes("H3", 0.02, 0.01, -0.01, 0.2, [0.02, -0.01])) == 4
    ok = dict.fromkeys(("H1", "H2", "H3", "H4", "H5"), False)
    assert "只有 H3" in R.conclusions(dict(ok, H3=True))[0]
    assert "不能归功于联邦" in R.conclusions(dict(ok, H2=True))[0]
    assert "代替" in R.conclusions(dict(ok, H1=True, H3=True))[0]


def test_pipeline_end_to_end_with_fakes(tmp_path, monkeypatch):
    """Whole run and report on fake tables: order of the stages, freezing, resume."""
    monkeypatch.setattr(X, "OUT", tmp_path)
    monkeypatch.setattr(X, "ROUNDS", (1, 2))
    monkeypatch.setattr(X, "N_CLIENTS", 3)
    monkeypatch.setattr(R, "N_RESAMPLE", 100)
    monkeypatch.setattr(X.C, "check_sha", lambda: "x")
    tables = {}
    for i, name in enumerate((X.DEV,) + X.JUDGE):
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
        (tmp_path / "tables").mkdir(exist_ok=True)
        for n in X.JUDGE:
            tables[n].to_csv(tmp_path / "tables" / f"{n}.csv", index=False)

    calls = []

    def fake_llm(names):
        for n in names:
            calls.append((n, (tmp_path / "selected.json").exists()))
            y = fake_load(n)[1]
            for m in ("ZERO", "COT128"):
                p = np.random.default_rng(len(m)).dirichlet(np.ones(4) * .5, len(y))
                p[np.arange(len(y)), y] += 1
                X.save_npz(X.llm_path(n, m), probs=p / p.sum(1, keepdims=True), pred=p.argmax(1))

    monkeypatch.setattr(X, "load_table", fake_load)
    monkeypatch.setattr(X, "write_tables", fake_write)
    X.pipeline(0, llm_fn=fake_llm, encoder=fake_encoder, timing_fn=lambda: None)
    assert calls == [("lt_dev", False), ("lt_k1", True), ("lt_k2", True)]
    R.main()
    text = (tmp_path / "DISTILL.md").read_text(encoding="utf8")
    assert "H5" in text and "FUSE-LOCAL" in text
    sel = json.loads((tmp_path / "selected.json").read_text(encoding="utf8"))
    assert set(sel["selected"]) == set(X.TRAINED) and len(sel["dev_scores"]) == 5 * 2 * 2
    X.pipeline(0, llm_fn=fake_llm, encoder=fake_encoder, timing_fn=lambda: None)     # resume
    (tmp_path / "selected.json").write_text("{}", encoding="utf8")
    with pytest.raises(AssertionError):
        X.verify_frozen()
