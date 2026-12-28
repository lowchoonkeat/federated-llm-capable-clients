import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import control_two_call as C
import control_two_call_report as R
from src.llm import LETTERS, label_prompt

CLASSES = ("Alpha", "Beta", "Gamma", "Delta")


class PositionLLM:
    """Probability of each letter depends on the class listed there, plus a letter bias."""
    weight = {"Alpha": 1.0, "Beta": 2.0, "Gamma": 3.0, "Delta": 4.0}

    def __init__(self):
        self.seen = []

    def label_probs(self, prompts, n):
        self.seen += prompts
        rows = []
        for p in prompts:
            names = [line.split(". ", 1)[1].split(":")[0]
                     for line in p.split("Categories:\n")[1].split("\n\n")[0].split("\n")]
            for line, name in zip(p.split("Categories:\n")[1].split("\n"), names):
                assert name.lower() in line.split(": ", 1)[1]     # help follows the class
            v = np.array([self.weight[c] for c in names]) + np.arange(n)[::-1] * 0.5
            rows.append(v / v.sum())
        return np.array(rows)


def test_reorder_alignment():
    llm = PositionLLM()
    p = C.reorder_probs(llm, CLASSES, ["SHOP"])
    w = np.array([1.0, 2, 3, 4])
    fwd = (w + np.array([1.5, 1, .5, 0])) / 13
    bwd = (w + np.array([0, .5, 1, 1.5])) / 13    # position bias reversed, in original order
    assert np.allclose(p[0], (fwd + bwd) / 2)
    assert llm.seen[1].index("A. Delta") < llm.seen[1].index("D. Alpha")


def test_review_insertion():
    base = label_prompt(CLASSES, "SHOP 1", 0, 0)
    s = C.review_prompt(CLASSES, "SHOP 1", 2)
    block = ("A first pass chose: C. Gamma\n"
             "Check whether this is correct and choose the best category.\n\n")
    assert s == base.replace(C.REPLY_LINE, block + C.REPLY_LINE)
    assert s.endswith("Transaction: SHOP 1\n\n" + block + C.REPLY_LINE)

    def head(x):    # the split used by LLM._next_logits
        return x[:x.index("\n\n", x.index("\nCategories:\n"))]
    assert head(s) == head(base) and "A first pass" not in head(s)
    assert LETTERS[2] == "C"


def test_augmented_and_empty():
    assert C.augmented("NOTE", "X", "a\nb") == "X (merchant purpose: a b)"
    assert C.augmented("COT24", "X", "why") == "X (reasoning: why)"
    assert C.augmented("COT128", "X", "why") == "X (reasoning: why)"
    assert C.augmented("REWRITE", "X", "words") == "X (plain wording: words)"
    for m in ("NOTE", "SHAM", "COT24", "REWRITE", "COT128"):
        assert C.augmented(m, "X", "") == "X"


def test_sham_constraints():
    groups = [f"g{i // 7}" for i in range(70)] + ["big"] * 30
    texts = [f"t{i // 2}" for i in range(100)]
    d = C.sham_donors(texts, groups)
    assert sorted(d) == list(range(100))
    assert all(groups[j] != groups[i] and texts[j] != texts[i] for i, j in enumerate(d))
    assert np.array_equal(d, C.sham_donors(texts, groups))


def test_holm():
    assert np.allclose(R.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(R.holm([0.5, 0.9]), [1.0, 1.0])


def _toy(seed=0, k=4):
    rng = np.random.default_rng(seed)
    gcls = rng.integers(0, k, 60)
    g = rng.integers(0, 60, 300)
    y = gcls[g]
    a = np.where(rng.random(300) < .7, y, rng.integers(0, k, 300))
    b = np.where(rng.random(300) < .5, y, rng.integers(0, k, 300))
    return y, a, b, np.array([f"g{i:02d}" for i in g])


def test_scores_match_sklearn():
    y, a, _, _ = _toy()
    f, acc, _ = R.scores(y, a, 4)
    assert np.isclose(f, f1_score(y, a, labels=range(4), average="macro", zero_division=0))


def test_permutation():
    y, a, b, g = _toy()
    assert R.permutation_p([(y, a, a, g)], n=500, n_class=4) == 1.0
    assert R.permutation_p([(y, y, (y + 1) % 4, g)], n=500, n_class=4) == 1 / 501


def test_stratified_group_resample():
    y, a, b, g = _toy()
    cls, size, tp, count = R.group_stats(y, a, g, 4)
    w = R.stratified_weights(cls, 50, np.random.default_rng(1))
    assert np.array_equal(w, np.round(w))
    for c in range(4):                       # group count per class is preserved
        assert (w[:, cls == c].sum(1) == (cls == c).sum()).all()
    # one replicate equals scoring the rows of the drawn groups, each group taken whole
    uniq = np.unique(g)
    rows = np.concatenate([np.tile(np.flatnonzero(g == u), int(m)) for u, m in zip(uniq, w[0])])
    fast = R.class_f1(*R.totals(w[:1], cls, size, tp, count)).mean()
    assert np.isclose(fast, R.scores(y[rows], a[rows], 4)[0])
    d = R.bootstrap_diff([(y, a, a, g)], n=100, n_class=4)
    assert np.all(d == 0)
