"""Checks of scripts/real_eval.py and real_report.py. Made-up participants, a fake LLM, a fake
encoder and temporary folders: the real transaction files are never opened and no model is run."""
import hashlib
import inspect
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import control_two_call as C
import real_eval as E
import real_report as R
import server_gen as G
from src.llm import LLM
from tests.test_study import fake_encoder

CLASSES = sorted(R.PRIMARY + ("Education", "Fees & Charges", "Housing", "Insurance",
                              "Other Income", "Travel"))
SECRETS = ("SECRETSHOP", "secretshop", "PPTSECRET", "RECSECRET", "NOTESECRET", "8765.43",
           "5432.19", "REASONSECRET")


class FakeLLM(LLM):
    """src.llm.LLM with its real cache and key code; the model is made up. Token 1 ends."""
    calls = []          # every prompt that reached the "model", over all instances

    def __init__(self, cache_path, lines=40):
        super().__init__("qwen3", cache_path=cache_path)
        self.lines, self.texts = lines, []

    def _load(self):
        if self.model is None:
            self.tok = types.SimpleNamespace(pad_token_id=0, batch_decode=self.decode)
            self.model = types.SimpleNamespace(
                generation_config=types.SimpleNamespace(eos_token_id=[1]), generate=self.generate)

    def _encode(self, prompts):
        self.batch = list(prompts)
        FakeLLM.calls += self.batch
        return {"input_ids": torch.zeros((len(prompts), 2), dtype=torch.long)}

    def generate(self, input_ids, **kw):
        new = []
        for prompt in self.batch:
            if '"' in prompt:       # examples and SYN: the class name is quoted
                cls = prompt.split('"')[1]
                k = torch.randint(0, 5000, (self.lines,)).tolist() if kw["do_sample"] \
                    else range(self.lines)
                text = "\n".join(f"{j + 1}. {cls} place {v}" for j, v in enumerate(k))
            else:                   # COT128: the reasoning quotes the description
                text = "REASONSECRET " + prompt.split("Description: ")[1].split("\n")[0]
            self.texts.append(text)
            new.append([100 + len(self.texts) - 1, 1])
        return torch.cat([input_ids, torch.tensor(new)], dim=1)

    def decode(self, new, skip_special_tokens):
        return [self.texts[row[0] - 100] for row in new.tolist()]

    def label_probs(self, prompts, n_classes):
        def compute(batch):
            FakeLLM.calls.extend(batch)
            out = []
            for p in batch:
                seed = int.from_bytes(hashlib.sha256(p.encode()).digest()[:4], "little")
                out.append(np.random.default_rng(seed).dirichlet(np.ones(n_classes)))
            return out
        return np.stack(self._run(f"label:{n_classes}", prompts, compute))

    def unload(self):
        self.model = None


def write_data(folder, notes=True):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    sizes = [9] * 14 + [8] * 16                        # 254 rows, 30 people
    rows = []
    for p, size in enumerate(sizes):
        for _ in range(size):
            i = len(rows)
            debit = i % 11 != 0
            empty = i % 50 == 7             # both amount columns empty
            desc = f"SECRETSHOP{rng.integers(60)}" if i % 3 else f"SECRETSHOP-own {i}"
            rows.append((f"RECSECRET{i:03d}", f"PPTSECRET{29 - p:02d}", "card", f" {desc} ",
                         8765.43 if debit and not empty else np.nan,
                         np.nan if debit or empty else 5432.19))
    t = pd.DataFrame(rows, columns=["record_id", "participant_id", "Transaction Type",
                                    "Transaction Description", "Debit Amount", "Credit Amount"])
    t.to_csv(folder / E.TRANSACTIONS, index=False)
    pd.DataFrame({"category": CLASSES[::-1], "records": 1}).to_csv(folder / E.CATEGORIES,
                                                                  index=False)
    (folder / "SPLIT_MANIFEST.csv").write_text("seed,record_id\n1,x\n", encoding="utf8")
    weights = np.where(np.isin(CLASSES, R.PRIMARY), 10.0, 1.0)
    labels = rng.choice(CLASSES, size=len(t), p=weights / weights.sum())
    if notes:
        pd.DataFrame({"record_id": t["record_id"][::-1], "participant_id": "x",
                      "note_text": "NOTESECRET", "reference_label": labels[::-1]}).to_csv(
            folder / R.LABELS, index=False)
    else:
        (folder / R.LABELS).write_bytes(b"\xff\xfe\x00 not a table \x81")


@pytest.fixture
def env(monkeypatch, tmp_path):
    write_data(tmp_path / "data")
    fed = tmp_path / "fed.json"
    fed.write_text(json.dumps({"selected": {"FED-S": {"lr": 0.003, "rounds": 2},
                                            "LOCAL-S": {"lr": 0.001, "rounds": 2}}}))
    syn = tmp_path / "syn.json"
    syn.write_text(json.dumps({"prompt": "G2", "per_prompt": {"G2": {"lr": 0.001, "rounds": 1}}}))
    monkeypatch.setattr(E, "OUT", tmp_path / "out")
    monkeypatch.setattr(E, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(E, "FED_SETTINGS", fed)
    monkeypatch.setattr(E, "SYN_SETTINGS", {"qwen3": syn, "phi4mini": tmp_path / "absent.json"})
    monkeypatch.setattr(E, "N_DRAWS", 3)
    monkeypatch.setattr(G, "N_CALLS", 2)
    monkeypatch.setattr(C, "wait_for_gpu", lambda *a, **k: None)
    FakeLLM.calls = []
    return tmp_path


def run_eval(**kw):
    llm_fn = kw.pop("llm_fn", lambda key, path: FakeLLM(path, **kw))
    E.pipeline("qwen3", 0, llm_fn=llm_fn, encoder=fake_encoder)


def public_text():
    files = [p for p in E.OUT.rglob("*") if p.is_file() and E.private() not in p.parents]
    assert files
    return "\n".join(p.read_text(encoding="utf8") for p in files)


# ------------------------------------------------------------------ plan, data, draws
def test_plan_and_constants():
    plan = (E.ROOT / E.PLAN).read_text(encoding="utf8")
    assert hashlib.sha256((E.ROOT / E.PLAN).read_bytes()).hexdigest() == E.PLAN_SHA
    assert all(c in plan for c in R.PRIMARY) and len(R.PRIMARY) == 8
    assert "default_rng([7700, d]).permutation(30)" in plan and "7800 + d" in plan
    assert (E.DRAW_SEED, E.INIT_SEED, E.SYN_SEED, R.BOOT_SEED, R.N_BOOT) == \
        (7700, 7800, 7600, 7900, 10000)
    assert (E.N_DRAWS, E.N_S, E.N_PEOPLE, E.N_ROWS) == (50, 6, 30, 254)


def test_load_data_format(env):
    classes, data = E.load_classes(), E.load_data()
    assert list(classes) == CLASSES
    raw = pd.read_csv(E.DATA_DIR / E.TRANSACTIONS)
    ids = sorted(raw["participant_id"].unique())
    assert [ids[k] for k in data["person"]] == list(raw["participant_id"])
    for text, desc, credit in zip(data["text"], data["desc"], raw["Credit Amount"]):
        assert text == ("[credit] " if pd.notna(credit) else "[debit] ") + desc
        assert desc == desc.strip() and "8765" not in text and "5432" not in text
    assert set(data) == {"record", "person", "text", "desc"}       # no label, no note


def test_both_amounts_empty_is_debit(env):
    raw = pd.read_csv(E.DATA_DIR / E.TRANSACTIONS)
    empty = np.flatnonzero(raw["Debit Amount"].isna() & raw["Credit Amount"].isna())
    assert len(empty) > 0
    data = E.load_data()
    assert all(data["text"][i].startswith("[debit] ") for i in empty)


def test_s_and_u_do_not_overlap(env):
    person = E.load_data()["person"]
    for d in range(50):
        s = E.draw_s(d)
        want = np.sort(np.random.default_rng([7700, d]).permutation(30)[:6])
        assert np.array_equal(s, want) and len(set(s)) == 6
        u = E.u_rows(person, d)
        assert not set(person[u]) & set(s) and len(set(person[u])) == 24
        assert len(u) + np.isin(person, s).sum() == 254


def test_draw_jobs_hold_only_s_labels(env):
    person = E.load_data()["person"]
    Xf = np.arange(254, dtype=np.float32)[:, None]
    cot = np.arange(254)                       # the pseudo label names its row
    jobs = E.draw_jobs("qwen3", Xf, person, cot)
    assert len(jobs) == 2 * E.N_DRAWS
    for job in jobs:
        d = job["seed"] - 7800
        assert [c[0] for c in job["clients"]] == list(E.draw_s(d))
        for k, x, y in job["clients"]:
            assert np.array_equal(y, np.flatnonzero(person == k))
            assert np.array_equal(x[:, 0].astype(int), y)
        assert np.array_equal(job["idx"], E.u_rows(person, d))
        assert np.array_equal(job["X_test"][:, 0].astype(int), job["idx"])
        assert (job["lr"], job["rounds"]) == E.fed_settings()[job["kind"]]


# ------------------------------------------------------------------ whole run
def test_labels_and_notes_never_reach_evaluation(env, monkeypatch):
    write_data(env / "data", notes=False)       # the label file cannot even be parsed
    seen, real = [], pd.read_csv

    def spy(path, *a, **kw):
        seen.append((Path(path).name, tuple(kw.get("usecols") or ())))
        return real(path, *a, **kw)

    monkeypatch.setattr(pd, "read_csv", spy)
    run_eval()
    assert {n for n, _ in seen} == {E.TRANSACTIONS, E.CATEGORIES}
    for _, cols in seen:
        assert cols and not {"reference_label", "note_text", "records"} & set(cols)
    source = (E.ROOT / "scripts" / "real_eval.py").read_text(encoding="utf8")
    assert "reference_label" not in source and "note_text" not in source
    assert FakeLLM.calls
    for prompt in FakeLLM.calls:
        assert not any(s in prompt for s in ("NOTESECRET", "PPTSECRET", "RECSECRET",
                                             "8765", "5432"))


def test_pipeline_report_and_privacy(env, monkeypatch, capsys):
    old = [E.ROOT / "data" / n for n in ("llm_cache.sqlite", "emb_cache.sqlite")]
    old = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in old if p.exists()}
    others = [E.ROOT / d / "run.log" for d in ("results_server_gen", "results_control",
                                               "results_partial")]
    others = {p: p.stat().st_size for p in others if p.exists()}
    run_eval()
    n_calls = len(FakeLLM.calls)
    assert (E.llm_dir("qwen3") / "llm_cache.sqlite").exists()
    for method in E.LABEL_METHODS:
        assert np.load(E.labels_path("qwen3", method))["probs"].shape == (254, 14)
    # seeds, client numbers and shapes of the stored predictions
    person = E.load_data()["person"]
    for d in range(3):
        a = np.load(E.draw_path("qwen3", "FED-S", d))
        b = np.load(E.draw_path("qwen3", "LOCAL-S", d))
        nu = len(E.u_rows(person, d))
        assert a["probs"].shape == (nu, 14) and b["probs"].shape == (6, nu, 14)
        assert np.array_equal(a["client"], E.draw_s(d))
    run_eval()                                  # resumable: nothing is computed again
    assert len(FakeLLM.calls) == n_calls

    seen, real = [], pd.read_csv

    def spy(path, *a, **kw):
        seen.append(tuple(kw.get("usecols") or ()))
        return real(path, *a, **kw)

    monkeypatch.setattr(pd, "read_csv", spy)
    results = R.report(n_boot=200)
    assert seen and all(c and "note_text" not in c for c in seen)

    text = public_text() + capsys.readouterr().out
    for s in SECRETS:
        assert s not in text, s
    md = (E.OUT / "REAL.md").read_text(encoding="utf8")
    assert "没有机构伦理委员会的批准或豁免文件" in md and "phi4mini 的" not in md
    assert "5 笔金额全空的交易按偏差记录 1 标为 [debit]" in md
    for x in results["qwen3"]["all"]["diffs"]:
        assert f"- {x['a']} − {x['b']}：{R.verdict(x['lo'], x['hi'])}" in md
    rows = pd.read_csv(E.OUT / "summary.csv")
    assert set(rows["variant"]) == {"all", "dedup"} and set(rows["llm"]) == {"qwen3"}
    assert results["qwen3"]["dedup"]["rows"] < results["qwen3"]["all"]["rows"]

    # an independent recomputation with sklearn
    classes, data = list(E.load_classes()), E.load_data()
    y = R.load_labels(data["record"], classes)
    primary = [classes.index(c) for c in R.PRIMARY]
    for method in ("FED-S", "LOCAL-S"):
        f1 = []
        for d in range(3):
            u = E.u_rows(person, d)
            p = np.atleast_2d(np.load(E.draw_path("qwen3", method, d))["probs"].argmax(-1))
            present = [c for c in primary if (y[u] == c).any()]
            f1.append(np.mean([f1_score(y[u], q, labels=present, average="macro",
                                        zero_division=0) for q in p]))
        assert results["qwen3"]["all"]["methods"][method]["f1"] == pytest.approx(np.mean(f1))
    maj = results["qwen3"]["all"]["methods"]["MAJ"]
    food = classes.index("Food & Dining")
    assert maj["acc"] == pytest.approx(np.mean(
        [(y[E.u_rows(person, d)] == food).mean() for d in range(3)]))
    assert maj["recall"][food] == 1

    for name in others:
        assert name.stat().st_size == others[name]
    for p, stat in old.items():
        assert (p.stat().st_mtime_ns, p.stat().st_size) == stat


def test_spawn_workers(env):
    person = E.load_data()["person"]
    Xf = E.features(list(E.load_data()["text"]), fake_encoder)
    jobs = E.draw_jobs("qwen3", Xf, person, np.arange(254) % 14)[:2]
    E.run_jobs(jobs, 2)
    assert all(Path(j["path"]).exists() for j in jobs)


def test_fewer_than_30_lines_is_recorded_not_fatal(env):
    run_eval(lines=2)
    counts = E.read_json(E.counts_path("qwen3"))["G2"]["0"]
    assert set(counts) == set(CLASSES) and all(0 < v["kept"] < 30 for v in counts.values())
    R.report(n_boot=20)
    assert "少于 30 条的类" in (E.OUT / "REAL.md").read_text(encoding="utf8")
    for s in SECRETS:
        assert s not in public_text()


def test_changed_file_after_freezing_stops(env):
    run_eval()
    with open(E.DATA_DIR / "SPLIT_MANIFEST.csv", "a", encoding="utf8") as f:
        f.write("2,y\n")
    with pytest.raises(E.SafeError, match="SPLIT_MANIFEST"):
        run_eval()
    with pytest.raises(E.SafeError, match="SPLIT_MANIFEST"):
        R.report(n_boot=10)


def test_outputs_without_frozen_stop(env):
    E.labels_path("qwen3", "ZERO").parent.mkdir(parents=True)
    E.labels_path("qwen3", "ZERO").write_bytes(b"x")
    with pytest.raises(E.SafeError, match="without"):
        run_eval()
    assert not FakeLLM.calls


def test_frozen_lists_the_required_files(env):
    E.freeze("qwen3")
    h = E.read_json(E.frozen_path("qwen3"))["hashes"]
    for name in (E.PLAN, *E.SCRIPTS, "src/llm.py", "src/fl.py", "scripts/partial.py",
                 "scripts/server_gen.py", "scripts/control_two_call.py",
                 "settings/results_partial", "settings/syn_qwen3",
                 *[f"data/{n}" for n in E.DATA_FILES]):
        assert name in h


# ------------------------------------------------------------------ second model
def test_second_model_needs_its_settings(env, monkeypatch):
    with pytest.raises(E.SafeError, match="SYN settings of phi4mini not found"):
        E.pipeline("phi4mini", 0, llm_fn=None, encoder=fake_encoder)
    assert E.llm_dir("phi4mini") != E.llm_dir("qwen3")
    assert E.frozen_path("phi4mini") != E.frozen_path("qwen3")
    monkeypatch.setitem(sys.modules, "second_llm", None)
    with pytest.raises(E.SafeError, match="not available"):
        E.make_llm("phi4mini", env / "c.sqlite")
    fake = types.ModuleType("second_llm")
    fake.Phi4Mini = lambda cache_path: ("phi", cache_path)
    monkeypatch.setitem(sys.modules, "second_llm", fake)
    assert E.make_llm("phi4mini", env / "c.sqlite") == ("phi", env / "c.sqlite")


def test_both_models_side_by_side(env, monkeypatch):
    run_eval()
    syn = env / "syn_phi.json"
    syn.write_text(E.SYN_SETTINGS["qwen3"].read_text())
    monkeypatch.setitem(E.SYN_SETTINGS, "phi4mini", syn)
    fake = types.ModuleType("second_llm")
    fake.OUT, fake.log = env / "their_results", print
    seen = []

    class Phi(FakeLLM):
        def _load(self):
            seen.append((fake.OUT, fake.log))
            super()._load()

    fake.Phi4Mini = Phi
    monkeypatch.setitem(sys.modules, "second_llm", fake)
    E.pipeline("phi4mini", 0, encoder=fake_encoder)
    assert seen and all(x == (E.llm_dir("phi4mini"), E.log) for x in seen)
    assert (fake.OUT, fake.log) == (env / "their_results", print) and not fake.OUT.exists()
    assert E.frozen_path("phi4mini").exists()
    results = R.report(n_boot=20)
    assert list(results) == ["qwen3", "phi4mini"]
    md = (E.OUT / "REAL.md").read_text(encoding="utf8")
    assert "phi4mini Macro-F1" in md and "第二个大模型 phi4mini（只作描述）" in md
    for s in SECRETS:
        assert s not in public_text()


def test_second_script_has_the_expected_class():
    """Only the interface is checked; no model is loaded."""
    second = pytest.importorskip("second_llm")
    assert issubclass(second.Phi4Mini, LLM)
    assert "cache_path" in inspect.signature(second.Phi4Mini.__init__).parameters


def test_foreign_error_messages_are_withheld(env, capsys):
    def boom():
        raise ValueError("SECRETSHOP 8765.43")

    with pytest.raises(SystemExit):
        E.guarded_main(boom)
    out = capsys.readouterr()
    assert "ValueError" in out.out and "SECRETSHOP" not in out.out + out.err + public_text()


# ------------------------------------------------------------------ metrics by hand
Y = np.array([0, 0, 1, 2])
PERSON = np.array([0, 0, 1, 1])
PRED = np.array([0, 1, 1, 1])
W = np.array([[1., 1.], [2., 0.], [0., 2.]])


def test_macro_f1_by_hand():
    # class 0: tp 1, fn 1 -> 2/3. class 1: tp 1, fp 2 (one from class 2, not primary) -> 1/2.
    f1, acc = R.weighted_metrics(*R.counts(Y, PRED, PERSON, 2, [0, 1]), W)
    # weights (2, 0): class 1 has no true sample and is left out; (0, 2): class 0 is.
    assert f1 == pytest.approx([7 / 12, 2 / 3, 2 / 3])
    assert acc == pytest.approx([0.5, 0.5, 0.5])
    two, _ = R.weighted_metrics(*R.counts(Y, np.stack([PRED, Y]), PERSON, 2, [0, 1]), W)
    assert two == pytest.approx([(7 / 12 + 1) / 2, (2 / 3 + 1) / 2, (2 / 3 + 1) / 2])


def test_resampling_and_paired_difference_by_hand():
    w = R.resample_weights(30, n=10000, seed=7900)
    assert w.shape == (10000, 30) and (w.sum(1) == 30).all()
    idx = np.random.default_rng(7900).integers(0, 30, size=(10000, 30))
    assert np.array_equal(w[17], np.bincount(idx[17], minlength=30))
    # two draws; the second one scores only participant 0 (class 1 absent)
    rows = [np.arange(4), np.arange(2)]
    preds = {"A": [PRED[None], PRED[None, :2]], "B": [Y[None], Y[None, :2]]}
    res = R.evaluate(Y, PERSON, 2, rows, preds, [0, 1], 3, W)
    assert res["A"]["f1"] == pytest.approx((7 / 12 + 2 / 3) / 2)
    assert res["B"]["f1"] == 1
    # weights (0, 2) leave the second draw without any sample: only the first counts
    assert res["A"]["f1_boot"] == pytest.approx([(7 / 12 + 2 / 3) / 2, 2 / 3, 2 / 3])
    d = R.difference(res, "B", "A")
    diffs = [1 - (7 / 12 + 2 / 3) / 2, 1 / 3, 1 / 3]
    assert d["diff"] == pytest.approx(diffs[0]) and d["positive"] == 2
    assert [d["lo"], d["hi"]] == pytest.approx(np.percentile(diffs, [2.5, 97.5]))
    assert res["A"]["recall"][:2] == pytest.approx([0.5, 1.0])


def test_dedup_and_sentences(monkeypatch):
    person = np.repeat(np.arange(30), 2)
    desc = np.array([f"d{i}" for i in range(60)], object)
    s, u = E.draw_s(0), E.u_rows(person, 0)
    desc[u[0]] = desc[np.flatnonzero(person == s[0])[0]].upper()
    assert np.array_equal(R.dedup_rows(desc, person, 0), u[1:])
    assert R.verdict(0.01, 0.2) == R.CONSISTENT
    assert R.verdict(-0.1, 0.1) == R.UNDECIDED and R.verdict(0.0, 0.1) == R.UNDECIDED
    assert R.verdict(-0.2, -0.01) == R.OPPOSITE
