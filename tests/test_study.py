import dataclasses
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from src import data as D
from src import fl
from src.llm import label_prompt
from src.methods import METHODS, Config, fuse_probs, run_method, with_note
from src.oracle import Oracle


def _h(text, n):
    raw = b""
    i = 0
    while len(raw) < n:
        raw += hashlib.sha256(f"{i}:{text}".encode()).digest()
        i += 1
    return np.frombuffer(raw[:n], dtype=np.uint8).astype(np.float32)


class FakeLLM:
    def __init__(self):
        self.seen = []

    def label_probs(self, prompts, n):
        self.seen += prompts
        p = np.stack([_h(x, n) ** 2 + 1 for x in prompts])
        return p / p.sum(1, keepdims=True)

    def notes(self, prompts):
        return [f"shop type {int(_h(p, 1)[0]) % 5}" for p in prompts]


def fake_encoder(texts):
    if not len(texts):
        return np.zeros((0, 384), np.float32)
    v = np.stack([_h(t, 384) - 127.5 for t in texts])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def fake_table(n=240):
    rng = np.random.default_rng(0)
    merchants = [f"SHOP {chr(65 + i)}{chr(65 + i // 3)}" for i in range(40)]
    m = rng.integers(0, 40, n)
    t = pd.DataFrame({"text": [merchants[i] + f" {rng.integers(99)}" for i in m],
                      "label": [f"Class{i % 4}" for i in m], "amount": rng.random(n) * 50,
                      "direction": -1.0, "location": [["A", "B"][i % 2] for i in m],
                      "account": "DEB"})
    t["group"] = [D.normalize(x) for x in t["text"]]
    return t


ROUNDS = 22     # covers both relabel cycles


def run(method, data, parts, oracle, seed=100, llm=None):
    cfg = METHODS[method]
    return run_method(cfg, data, parts, llm=llm or FakeLLM(), encoder=fake_encoder, seed=seed,
                      sup_labels=oracle.train_labels_for_sup() if cfg.true_labels else None,
                      rounds=ROUNDS)


@pytest.fixture(scope="module")
def setup():
    data, oracle = D.make_split(fake_table(), "d1", 100)
    parts = oracle.dirichlet_partition(5, 0.3, 100)
    return data, oracle, parts


@pytest.fixture(scope="module")
def results(setup):
    data, oracle, parts = setup
    return {m: run(m, data, parts, oracle) for m in METHODS}


@pytest.mark.parametrize("name", ["d1", "d2"])
def test_train_test_groups_disjoint(name):
    for seed in [100, 0, 1, 9]:
        data, _ = D.load(name, seed)
        assert not set(data.train.group) & set(data.test.group)
        share = len(data.test) / (len(data.test) + len(data.train))
        assert 0.25 < share <= 0.3005


def test_partition_covers_and_min_size(setup):
    data, _, parts = setup
    assert sorted(np.concatenate(parts).tolist()) == list(range(len(data.train)))
    assert min(map(len, parts)) >= 5


def test_data_has_no_labels(setup):
    data, _, _ = setup
    names = {f.name for f in dataclasses.fields(data.train)} | {f.name for f in dataclasses.fields(data)}
    assert not names & {"label", "labels", "y", "category"}


def test_predictions_independent_of_true_labels(setup, results):
    data, oracle, parts = setup
    rng = np.random.default_rng(1)
    bad = Oracle(rng.permutation(oracle.train_labels_for_sup()),
                 rng.integers(0, 4, len(data.test)), data.test.group.astype(str))
    for method in METHODS:
        if method == "SUP":
            continue
        again = run(method, data, parts, bad)       # same fixed partition
        assert np.array_equal(again["pred"], results[method]["pred"]), method
        assert np.array_equal(again["probs"], results[method]["probs"]), method


def test_reproducible(setup, results):
    data, oracle, parts = setup
    for method in ["AB", "AB-rand", "B-Auto", "SUP"]:
        assert np.array_equal(run(method, data, parts, oracle)["probs"], results[method]["probs"])


def test_budget_not_exceeded(setup, results):
    data, _, parts = setup
    for name, r in results.items():
        if "budget_used" not in r:
            continue
        p = r["parts"]
        cap = sum(2 * int(np.ceil(0.15 * len(x))) for x in p)
        assert all(used <= budget for used, budget in r["budget_used"]), name
        assert len(r["queried"]) <= cap, name
        assert r["mask"].sum() <= int(np.ceil(0.3 * len(data.test))), name
    assert results["AB"]["calls"]["llm_calls"] > 0


def test_coefficients_bounded_and_normalised(results):
    for name, r in results.items():
        for rnd, mult, coef in r.get("weight_log", []):
            assert np.all((mult >= 0.75 - 1e-12) & (mult <= 1.25 + 1e-12)), name
            assert abs(coef.sum() - 1) < 1e-9
            if rnd <= 5:
                assert np.allclose(mult, 1)
    coef, mult = fl.bounded_coefficients([10, 20], [3.0, 0.1])
    assert mult.tolist() == [1.25, 0.75] and abs(coef.sum() - 1) < 1e-12


def test_examples_stay_inside_client(setup):
    data, oracle, parts = setup
    llm = FakeLLM()
    run("AB", data, parts, oracle, llm=llm)
    owner = {}
    for k, ids in enumerate(parts):
        for i in ids:
            owner.setdefault(data.train.text[i], set()).add(k)
    few_shot = [p for p in llm.seen if "\nExamples:\n" in p]
    assert few_shot
    for p in few_shot:
        texts = [line[len("Transaction: "):] for line in p.split("\n")
                 if line.startswith("Transaction: ")]
        assert set.intersection(*(owner[t] for t in texts))
        assert len(texts) <= 5


def test_ablations_differ_by_one_switch():
    base = dataclasses.asdict(METHODS["AB"])
    expected = {"AB-rand": "select", "AB-ent": "select", "AB-fair": "select",
                "AB-nonote": "note", "AB-noagg": "agg", "AB-noGMM": "gmm"}
    for name, field in expected.items():
        other = dataclasses.asdict(METHODS[name])
        assert [k for k in base if base[k] != other[k]] == [field], name


# ---------------------------------------------------------------- improvement round 1
ROUND1 = dict(rounds=ROUNDS, gmm_start=7, cycles=(7, 14))


def round1_ab(**kw):
    return dataclasses.replace(METHODS["AB"], **ROUND1, fuse=True, test_rule="entmargin", **kw)


def run_cfg(cfg, data, parts, llm=None):
    return run_method(cfg, data, parts, llm=llm or FakeLLM(), encoder=fake_encoder, seed=100)


def test_defaults_are_the_frozen_behaviour(setup, results):
    d = Config()
    assert (d.rounds, d.lr, d.epochs, d.gmm_start, d.cycles) == (30, 1e-3, 2, 5, (10, 20))
    assert (d.prior_adjust, d.noisy_kl, d.b_entropy, d.note_dropout, d.fuse, d.test_rule) == \
        (False, 0.5, 0.65, 0.5, False, "")
    data, _, parts = setup
    for name in ["ZSD-FedAvg", "A-Fed", "AB"]:
        explicit = dataclasses.replace(METHODS[name], rounds=ROUNDS, gmm_start=5, cycles=(10, 20))
        assert np.array_equal(run_cfg(explicit, data, parts)["probs"], results[name]["probs"]), name


def test_prior_adjust_values():
    p = np.array([[0.8, 0.2], [0.6, 0.4]])
    expected = np.array([[0.8 / 0.7, 0.2 / 0.3], [0.6 / 0.7, 0.4 / 0.3]])
    expected /= expected.sum(1, keepdims=True)
    assert np.allclose(fl.prior_adjust(p), expected)
    assert np.allclose(fl.prior_adjust(torch.tensor(p)).numpy(), expected)
    zero = fl.prior_adjust(np.array([[1.0, 0.0], [1.0, 0.0]]))     # floored column mean
    assert np.allclose(zero, [[1, 0], [1, 0]])


def test_noisy_kl_zero_keeps_batch_mean():
    x = torch.from_numpy(fl.build_features(fake_encoder(["a", "b", "c", "d"]), np.ones(4), np.ones(4)))
    y = torch.tensor([0, 1, 0, 1])
    gp = torch.full((4, 2), 0.5)
    noisy = torch.zeros(4, dtype=torch.bool)
    model = fl.make_model(2, 0)
    before = [p.detach().clone() for p in model.parameters()]
    fl.local_train(model, x, y, seed=1, clean=noisy, global_probs=gp, noisy_kl=0.0)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_fuse_values():
    p = fuse_probs(np.array([[0.9, 0.1]]), np.array([[0.2, 0.8]]))
    raw = np.sqrt([0.18, 0.08])
    assert np.allclose(p[0], raw / raw.sum())


@pytest.mark.parametrize("name", ["AB", "ZSD-FedAvg", "A-Fed", "B-Auto"])
def test_fuse_llm_calls_equal_budget(setup, name):
    data, _, parts = setup
    cfg = dataclasses.replace(METHODS[name], **ROUND1, fuse=True)
    llm = FakeLLM()
    r = run_cfg(cfg, data, parts, llm=llm)
    budget = int(np.ceil(0.3 * len(data.test)))
    assert r["mask"].sum() == budget
    assert r["test_calls"]["llm_label_calls"] == budget
    assert r["test_calls"]["llm_note_calls"] == (budget if cfg.note else 0)
    assert r["test_calls"]["llm_calls"] == budget * (2 if cfg.note else 1)
    assert np.array_equal(r["probs"][~r["mask"]], run_cfg(
        dataclasses.replace(cfg, fuse=False, test_rule="entmargin"), data, parts)["probs"][~r["mask"]])


def test_new_options_never_see_truth(setup):
    data, _, parts = setup
    cfg = round1_ab(prior_adjust=True, noisy_kl=0.0)
    a = run_cfg(cfg, data, parts)
    # same unlabelled data, completely different ground truth in the oracle
    table = fake_table()
    table["label"] = np.random.default_rng(2).permutation(table["label"].to_numpy())
    data2, _ = D.make_split(table, "d1", 100)
    assert np.array_equal(data2.train.text, data.train.text)
    b = run_cfg(cfg, data2, parts)
    assert np.array_equal(a["probs"], b["probs"]) and a["gmm_first"]["round"] == 8


# ---------------------------------------------------------------- improvement round 2
import round1 as R1
import round2 as R2
import round2_report as RR
from src.llm import note_prompt


def round2_configs(clean_agree=True, note_feature=True):
    sh = dict(rounds=ROUNDS, gmm_start=7, cycles=(7, 14))
    r1 = {"shared": dataclasses.replace(Config(), **sh),
          "AB": round1_ab(),
          "A-Fed": dataclasses.replace(METHODS["A-Fed"], **sh),
          "B-Auto": dataclasses.replace(METHODS["B-Auto"], **sh)}
    chosen = {m: g[0] for m, g in R2.tune_grids(r1).items()}
    chosen["AB2"] = dataclasses.replace(chosen["AB2"], clean_agree=clean_agree,
                                        note_feature=note_feature)
    return R2.judge_configs(r1, chosen)


def test_round2_defaults_unchanged():
    d = Config()
    assert (d.note_all, d.note_in_prompt, d.note_feature, d.clean_agree, d.cycle_budget,
            d.test_budget) == (False, False, True, False, 0.15, 0.30)


def test_note_prompt_format(setup):
    data, _, parts = setup
    assert with_note("TESCO 12", "grocery shop") == "TESCO 12 (merchant purpose: grocery shop)"
    assert with_note("TESCO 12", "") == "TESCO 12"
    notes = dict(zip(data.train.text, FakeLLM().notes([note_prompt(t) for t in data.train.text])))
    llm = FakeLLM()
    run_cfg(round2_configs()["AB2"], data, parts, llm=llm)
    few = [p for p in llm.seen if "\nExamples:\n" in p]
    assert few
    for p in few:       # targets and demonstrations are both written with their note
        for line in p.split("\n"):
            if line.startswith("Transaction: "):
                raw = line[len("Transaction: "):].split(" (merchant purpose: ")[0]
                assert line == f"Transaction: {with_note(raw, notes[raw])}"
    llm = FakeLLM()
    run_cfg(round2_configs()["AB2-labelonly"], data, parts, llm=llm)
    assert not any("merchant purpose" in p for p in llm.seen)


class Recorder(FakeLLM):
    def __init__(self):
        super().__init__()
        self.note_requests = []

    def notes(self, prompts):
        self.note_requests += prompts
        return super().notes(prompts)


def test_clean_agree_logic(setup, monkeypatch):
    data, _, parts = setup
    seen = []
    monkeypatch.setattr(fl, "gmm_clean_mask", lambda losses, seed, **k: np.zeros(len(losses), bool))
    train0 = fl.local_train

    def spy(model, x, y, **kw):
        if kw["clean"] is not None:
            seen.append(kw["clean"].numpy().copy())
        return train0(model, x, y, **kw)

    monkeypatch.setattr(fl, "local_train", spy)
    cfg = round2_configs()["AB2"]
    r = run_cfg(cfg, data, parts)
    llm = FakeLLM()
    zero = llm.label_probs([label_prompt(data.classes, t, a, d) for t, a, d in
                            zip(data.train.text, data.train.amount, data.train.direction)], 4).argmax(1)
    notes = llm.notes([note_prompt(t) for t in data.train.text])
    noted = llm.label_probs([label_prompt(data.classes, with_note(t, n), a, d) for t, n, a, d in
                             zip(data.train.text, notes, data.train.amount, data.train.direction)],
                            4).argmax(1)
    agree = zero == noted
    assert 0 < agree.sum() < len(agree)
    # before any relabel cycle has taken effect (round 8 follows the cycle at round 7):
    # the GMM mask is all False here, so clean == agreement minus relabelled samples
    n_clients = len(parts)
    relabelled_first = np.zeros(len(data.train), bool)
    got = np.concatenate(seen[:n_clients])
    want = np.concatenate([agree[ids] for ids in parts])
    ids_all = np.concatenate(parts)
    assert not (got & ~want).any()                  # never clean without agreement
    lost = ids_all[want & ~got]                     # agreed but noisy -> must be relabelled
    assert set(lost) <= set(r["queried"]) and len(lost) > 0
    assert not set(ids_all[got]) & set(lost)
    # second robust phase: every relabelled sample follows the GMM only
    last = np.concatenate(seen[-n_clients:])
    assert not last[np.isin(ids_all, r["queried"])].any()
    assert np.array_equal(last, (agree[ids_all] & ~np.isin(ids_all, r["queried"])))


def test_notes_not_repeated_or_recounted(setup):
    data, _, parts = setup
    llm = Recorder()
    r = run_cfg(round2_configs()["AB2"], data, parts, llm=llm)
    budget = int(np.ceil(0.3 * len(data.test)))
    assert len(r["queried"]) > 0
    assert r["calls"]["llm_note_calls"] == len(data.train) + budget == len(llm.note_requests)


@pytest.mark.parametrize("name", list(round2_configs()))
def test_round2_test_calls(setup, name):
    data, oracle, parts = setup
    cfg = round2_configs()[name]
    r = run_method(cfg, data, parts, llm=FakeLLM(), encoder=fake_encoder, seed=100,
                   sup_labels=oracle.train_labels_for_sup() if cfg.true_labels else None)
    n, b = len(data.test), int(np.ceil(0.3 * len(data.test)))
    a2 = int(np.ceil(0.6 * len(data.test)))
    want = {"AB2": (b, b), "A2": (a2, 0), "B2": (b, b), "AB2-noA": (b, b), "AB2-noB": (b, 0),
            "AB2-labelonly": (b, b), "AB2-nofuse": (0, b), "LLM0": (n, 0), "LLM-note": (n, n),
            "A-Fed+fuse": (b, 0), "B-Auto+fuse": (b, b), "SUP": (0, 0), "ZSD-FedAvg": (0, 0)}[name]
    assert (r["test_calls"]["llm_label_calls"], r["test_calls"]["llm_note_calls"]) == want
    if name == "AB2-noA":
        assert len(r["queried"]) == 0 and r["mask"].sum() == b
    if name == "AB2-noB":
        assert r["calls"]["llm_note_calls"] == 0


def test_no_note_feature_keeps_slm_blind(setup):
    data, _, parts = setup
    cfg = round2_configs(clean_agree=False, note_feature=False)["AB2"]
    r = run_cfg(cfg, data, parts)
    assert np.array_equal(r["probs"][~r["mask"]].argmax(1), r["pred_before"][~r["mask"]])
    assert r["test_calls"]["llm_note_calls"] == int(r["mask"].sum())
    off = run_cfg(dataclasses.replace(cfg, fuse=False), data, parts)
    assert off["test_calls"]["llm_calls"] == 0 and np.array_equal(off["pred"], off["pred_before"])


def test_round2_ablation_differences():
    c = round2_configs()
    base = dataclasses.asdict(c["AB2"])
    expected = {"AB2-noA": {"gmm", "relabel", "select", "clean_agree"},
                "AB2-noB": {"note", "note_all", "note_in_prompt", "clean_agree"},
                "AB2-labelonly": {"note_in_prompt", "clean_agree"},
                "AB2-nofuse": {"fuse"}}
    for name, fields in expected.items():
        other = dataclasses.asdict(c[name])
        assert {k for k in base if base[k] != other[k]} == fields, name
    assert c["A2"].cycle_budget == 0.5 and c["A2"].test_budget == 0.6 and c["AB2"].agg == "fedavg"


@pytest.mark.parametrize("name", ["AB2", "A2", "B2", "AB2-noA", "LLM-note"])
def test_round2_never_sees_truth(setup, name):
    data, _, parts = setup
    cfg = round2_configs()[name]
    table = fake_table()
    table["label"] = np.random.default_rng(3).permutation(table["label"].to_numpy())
    data2, _ = D.make_split(table, "d1", 100)
    assert np.array_equal(data2.train.text, data.train.text)
    assert np.array_equal(run_cfg(cfg, data, parts)["probs"], run_cfg(cfg, data2, parts)["probs"])


def test_verdict_rule():
    assert RR.passes([0.01] * 10)
    assert not RR.passes([0.05] * 7 + [-0.001] * 3)     # only 7 wins
    assert not RR.passes([0.001] * 9 + [-0.2])          # CI reaches below zero


# ---------------------------------------------------------------- improvement round 3
import round3 as R3


def test_lt_structure():
    d2, raw = D.load_table("d2"), D._clean_d2()
    tables = {n: D.load_table(n) for n in ("lt_dev", "lt_j1", "lt_j2")}
    groups = {n: set(t["group"]) for n, t in tables.items()}
    assert groups["lt_dev"] <= set(d2["group"])
    for n in ("lt_j1", "lt_j2"):
        assert not groups[n] & set(d2["group"])
    assert not groups["lt_j1"] & groups["lt_j2"] and not groups["lt_dev"] & groups["lt_j1"]
    sizes = D.lt_sizes(16)
    assert sizes[0] == 1000 and sizes[-1] == 20 and sizes == sorted(sizes, reverse=True)
    for n, t in tables.items():
        assert D.N_CLIENTS[n] == 20
        assert t["label"].nunique() == 16 and "Fees" not in set(t["label"])
        assert t["text"].is_unique and set(t["text"]) <= set(raw["text"])
        assert (t.groupby("group")["label"].nunique() == 1).all()
        assert (t[["amount", "direction"]] == 0).all().all()
        assert (t[["location", "account"]] == "").all().all()
        assert list(t["group"]) == [D.normalize(x, True) for x in t["text"]]
        order = np.random.default_rng(D.LT_SEEDS[n]).permutation(sorted(t["label"].unique()))
        counts = t["label"].value_counts()
        assert all(counts[c] <= s for c, s in zip(order, sizes))
        pd.testing.assert_frame_equal(D.load_lt_table(n), t.drop(columns="group"))
        data, _ = D.load(n, 100)
        assert not set(data.train.group) & set(data.test.group) and len(data.classes) == 16
    with pytest.raises(ValueError):
        D.load_table("d3")


def test_old_tables_unchanged():
    want = {"d1": "bae9e9874fd5e9ca143ea1e1dcdc106af5b3bbf40f0ec21c3473037006a177ff",
            "d2": "9f98a7dde4b5d3abfe0a1bdf86d9d7d2b53387398cfadd3f6e3160af170a890f"}
    for name, sha in want.items():
        csv = D.load_table(name).to_csv(index=False)
        assert hashlib.sha256(csv.encode()).hexdigest() == sha, name


def test_la_loss(monkeypatch):
    x = torch.from_numpy(fl.build_features(fake_encoder(list("abcd")), np.ones(4), np.ones(4)))
    y = torch.tensor([0, 0, 0, 1])
    seen = []
    ce = torch.nn.functional.cross_entropy

    def spy(logits, target, **kw):
        seen.append(logits.detach().clone())
        return ce(logits, target, **kw)

    monkeypatch.setattr(fl.F, "cross_entropy", spy)
    models = {}
    for la in (0.0, 1.0):
        models[la] = fl.make_model(3, 0)
        fl.local_train(models[la], x, y, seed=1, epochs=1, la=la)
    prior = torch.log(torch.tensor([4.0, 2.0, 1.0]) / 7)        # add-one smoothed
    assert torch.allclose(seen[1] - seen[0], prior.expand(4, 3), atol=1e-6)
    assert any(not torch.equal(a, b) for a, b in
               zip(models[0.0].parameters(), models[1.0].parameters()))
    default = fl.make_model(3, 0)
    fl.local_train(default, x, y, seed=1, epochs=1)
    assert all(torch.equal(a, b) for a, b in zip(default.parameters(), models[0.0].parameters()))


def test_la_leaves_kl_term_alone():
    x = torch.from_numpy(fl.build_features(fake_encoder(list("abcd")), np.ones(4), np.ones(4)))
    y, gp = torch.tensor([0, 0, 0, 1]), torch.full((4, 2), 0.5)
    noisy = torch.zeros(4, dtype=torch.bool)
    a, b = fl.make_model(2, 0), fl.make_model(2, 0)
    fl.local_train(a, x, y, seed=1, clean=noisy, global_probs=gp)
    fl.local_train(b, x, y, seed=1, clean=noisy, global_probs=gp, la=1.0)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_la_reaches_local_train(setup, monkeypatch):
    data, _, parts = setup
    seen = set()
    train0 = fl.local_train

    def spy(model, x, y, **kw):
        seen.add(kw["la"])
        return train0(model, x, y, **kw)

    monkeypatch.setattr(fl, "local_train", spy)
    assert Config().la == 0.0
    run_cfg(Config(rounds=2), data, parts)
    assert seen == {0.0}
    seen.clear()
    run_cfg(Config(rounds=2, la=1.0), data, parts)
    assert seen == {1.0}


@pytest.mark.parametrize("method", list(R3.GRID_METHODS))
def test_full_fusion(setup, method):
    data, _, parts = setup
    cfg = dataclasses.replace(R3.grids()[method][3], rounds=ROUNDS, gmm_start=7, cycles=(7, 14))
    assert cfg.test_budget == 1.0 and cfg.la == 1.0 and cfg.fuse
    llm = Recorder()
    r = run_cfg(cfg, data, parts, llm=llm)
    n = len(data.test)
    assert r["mask"].all() and len(r["mask"]) == n
    assert r["test_calls"]["llm_label_calls"] == n
    assert r["test_calls"]["llm_note_calls"] == (n if cfg.note else 0)
    assert r["calls"]["llm_note_calls"] == len(llm.note_requests)


def test_round3_grid():
    g = R3.grids()
    base = R3.base_configs()
    assert sum(map(len, g.values())) == 20 and len(R3.jobs()) == 60
    assert len({(m, R1.config_json(c), s) for _, m, c, s in R3.jobs()}) == 60
    for method, name in R3.GRID_METHODS.items():
        assert [(c.la, c.test_budget) for c in g[method]] == [(0, .3), (0, 1), (1, .3), (1, 1)]
        for c in g[method]:
            assert dataclasses.replace(c, la=0.0, test_budget=base[name].test_budget) == base[name]
