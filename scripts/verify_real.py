"""Independent re-computation of REAL_DATA_PLAN.md (own metric and bootstrap code; imports none of
the project's scripts). Written before any score was seen. Prints aggregates only.
Usage: python scripts/verify_real.py [qwen3|phi4mini]"""
import csv
import json
import pathlib
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "code" / "dataset" / "EXPANDED_V2_DATASET_254"
KEY = sys.argv[1] if len(sys.argv) > 1 else "qwen3"
PRIV = ROOT / "results_real" / "private" / KEY


def rows(name):
    with open(DATA / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


tx = rows("stage_b_transactions.csv")
lab = {r["record_id"]: r["reference_label"].strip()
       for r in rows("stage_b_owner_notes_with_confirmed_labels.csv")}
classes = sorted(r["category"].strip() for r in rows("CATEGORY_DISTRIBUTION.csv"))
y = np.array([classes.index(lab[r["record_id"]]) for r in tx])
people = sorted({r["participant_id"] for r in tx})
person = np.array([people.index(r["participant_id"]) for r in tx])
desc = [r["Transaction Description"].strip().lower() for r in tx]
tag = ["[credit] " if r["Credit Amount"].strip() else "[debit] " for r in tx]
assert (len(tx), len(people), len(classes)) == (254, 30, 14)
assert (tag.count("[debit] "), tag.count("[credit] ")) == (243, 11)
MAIN = [c for c in range(14) if (y == c).sum() >= 5]
assert len(MAIN) == 8


def npz(p):
    return np.load(PRIV / p)


cot = npz("labels_COT128.npz")["probs"].argmax(1)
zero = npz("labels_ZERO.npz")["probs"].argmax(1)
emb = npz("preds/emb_zs.npz")["sims"].argmax(1)
syn = [npz(f"preds/SYN_r{r}.npz")["probs"].astype(float) for r in range(5)]
draws, S_all = [], []
for d in range(50):
    S = set(np.random.default_rng([7700, d]).permutation(30)[:6].tolist())
    S_all.append(S)
    u = np.array([i for i in range(254) if person[i] not in S])
    f, l = npz(f"preds/FED-S_d{d:02d}.npz"), npz(f"preds/LOCAL-S_d{d:02d}.npz")
    assert np.array_equal(f["idx"], u) and np.array_equal(l["idx"], u)
    assert set(f["client"].tolist()) == S == set(l["client"].tolist())
    fp, sp = f["probs"].astype(float), syn[d % 5][u]
    seen = {desc[i] for i in range(254) if person[i] in S}
    draws.append((u, {"FED-S": [fp.argmax(1)], "LOCAL-S": [q.argmax(1) for q in l["probs"]],
                      "EMB-ZS": [emb[u]], "SYN-CLS": [sp.argmax(1)],
                      "FUSE": [(fp + sp).argmax(1)], "MAJ": [np.full(len(u), classes.index("Food & Dining"))],
                      "LLM-COT": [cot[u]], "LLM-ZERO": [zero[u]]},
                  np.array([desc[i] not in seen for i in u])))
METHODS = list(draws[0][1])


def macro(t, p, w=None):
    present = [c for c in MAIN if (t == c).any() and (w is None or w[t == c].sum() > 0)]
    return f1_score(t, p, labels=present, average="macro", sample_weight=w, zero_division=0)


def point(method, dedup):
    out = []
    for u, pr, keep in draws:
        k = keep if dedup else np.ones(len(u), bool)
        out.append([np.mean([macro(y[u][k], p[k]) for p in pr[method]]),
                    np.mean([accuracy_score(y[u][k], p[k]) for p in pr[method]])])
    return np.array(out)


summary = {}
for r in csv.DictReader(open(ROOT / "results_real" / "summary.csv", encoding="utf8")):
    summary[(r["llm"], r["variant"], r["item"], r["metric"])] = r

worst = 0.0
pts = {}
for dedup in (False, True):
    v = "dedup" if dedup else "all"
    print("==", v)
    for m in METHODS:
        a = point(m, dedup)
        pts[v, m] = a
        got = (a[:, 0].mean(), a[:, 1].mean())
        want = [float(summary[KEY, v, m, k]["value"]) for k in ("macro_f1_8", "accuracy")]
        worst = max(worst, abs(got[0] - want[0]), abs(got[1] - want[1]))
        print(f"{m:9s} F1 {got[0]:.4f} acc {got[1]:.4f}")
print("largest difference to the report", worst)
assert worst < 1e-9

# own bootstrap with another seed: 2000 resamples with a direct confusion-count implementation
B = 2000
W = np.random.default_rng(99).multinomial(30, np.ones(30) / 30, size=B).astype(float)


def boot(method, dedup):
    acc = np.zeros((50, B))
    for i, (u, pr, keep) in enumerate(draws):
        k = keep if dedup else np.ones(len(u), bool)
        t, w = y[u][k], W[:, person[u][k]]
        vals = []
        for p in pr[method]:
            p = p[k]
            num, den = np.zeros(B), np.zeros(B)
            for c in MAIN:
                sup = w[:, t == c].sum(1)
                hit = w[:, (t == c) & (p == c)].sum(1)
                size = w[:, p == c].sum(1)
                has = sup > 0
                num += np.where(has, 2 * hit / np.maximum(sup + size, 1e-300), 0)
                den += has
            vals.append(num / den)
        acc[i] = np.mean(vals, 0)
    return np.nanmean(acc, 0)


for dedup in (False, True):
    v = "dedup" if dedup else "all"
    fed = boot("FED-S", dedup)
    for m in ("LOCAL-S", "EMB-ZS", "SYN-CLS", "MAJ"):
        d = fed - boot(m, dedup)
        lo, hi = np.percentile(d, [2.5, 97.5])
        diff = pts[v, "FED-S"][:, 0] - pts[v, m][:, 0]
        r = summary[KEY, v, f"FED-S - {m}", "macro_f1_8_diff"]
        print(f"{v} FED-S - {m}: {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] >0 {(diff > 1e-12).sum()}/50 "
              f"| report {float(r['value']):+.4f} [{float(r['ci_lo']):+.4f}, {float(r['ci_hi']):+.4f}] "
              f"{r['draws_positive']}")
print("mean number of true classes in S",
      np.mean([len({y[i] for i in range(254) if person[i] in S}) for S in S_all]))
print("same-description U rows", 1 - np.mean([k.mean() for _, _, k in draws]))
print(json.dumps({"distinct descriptions": len(set(desc))}))
