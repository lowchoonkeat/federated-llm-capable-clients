"""独立重算 results_partial 的判定（不导入 partial*.py / distill*.py / control*.py）。写于看到任何成绩之前。"""
import csv
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

R, K, B, M = "results_partial/", 14, 10000, 4
TNO = {"lt_p1": 1, "lt_p2": 2}
s = json.load(open(R + "selected.json", encoding="utf8"))
sel = s["selected"]

# 从开发成绩重新选设置
for m in sel:
    b = min((r for r in s["dev_scores"] if r["method"] == m),
            key=lambda r: (-round(r["f1"], 12), r["rounds"], r["lr"], -r["tau"]))
    assert (b["lr"], b["rounds"]) == (sel[m]["lr"], sel[m]["rounds"]), m
    assert m != "FED-SEMI" or b["tau"] == sel[m]["tau"]
b = min(s["dev_emb_scores"], key=lambda r: (-round(r["f1"], 12), r["variant"]))
assert b["variant"] == s["emb_variant"]


def capable(t, f, r, m):
    return np.sort(np.random.default_rng([7400, TNO[t], f, r]).permutation(20)[:m])


T = []
for t in TNO:
    d = pd.read_csv(f"{R}tables/{t}.csv", keep_default_na=False)
    cl = sorted(d.label.unique())
    assert len(cl) == K
    y, g, n = d.label.map(cl.index).to_numpy(), d.group.to_numpy().astype(str), len(d)
    P = {}

    def pooled(method, m_file, rounds, r, pick=None):
        full, fold = None, np.full(n, -1)
        for f in range(5):
            z = np.load(f"{R}preds/judge_{t}_{method}_m{m_file}_f{f}_r{r}.npz")
            p = z[f"probs{rounds}"].astype(float)
            if pick:
                order = list(z["client"])
                p = p[[order.index(k) for k in capable(t, f, r, pick)]]
            elif method in ("FED-S", "SUP-S", "FED-SEMI"):
                assert list(z["client"]) == list(capable(t, f, r, m_file))
            p = p if p.ndim == 3 else p[None]
            if full is None:
                full = np.full((len(p), n, K), np.nan)
            assert (fold[z["idx"]] == -1).all()
            fold[z["idx"]], full[:, z["idx"]] = f, p
        assert (fold >= 0).all() and not np.isnan(full).any()
        assert pd.Series(fold).groupby(g).nunique().max() == 1
        return full

    def add(name, method, m, setting):
        P[name] = np.stack([pooled(method, m, sel[setting]["rounds"], r).argmax(-1) for r in range(5)])

    for m in (20, 10, 4, 2):
        add(f"FED-S@{m}", "FED-S", m, "FED-S")
    for m in (10, 4, 2):
        add(f"FED-SEMI@{m}", "FED-SEMI", m, "FED-SEMI")
        q = [pooled("LOCAL-S", 10, sel["LOCAL-S"]["rounds"], r, m) for r in range(5)]
        P[f"LOCAL-S@{m}"] = np.stack([x.argmax(-1) for x in q])
        P[f"ENS-S@{m}"] = np.stack([x.mean(0).argmax(-1)[None] for x in q])
    add("CEN-S", "CEN-S", 4, "CEN-S")
    add("FED-MIX", "FED-MIX", 4, "FED-S")
    add("SUP-S", "SUP-S", 4, "FED-S")
    for a, k in (("LLM-COT", "COT128"), ("LLM-ZERO", "ZERO"), ("LLM-SMALL", "SMALL")):
        P[a] = np.array([[np.load(f"{R}llm/{t}_{k}.npz")["probs"].argmax(1)]] * 5)
    z = np.load(f"{R}preds/judge_{t}_EMB-ZS.npz")
    for v in "abc":
        P[f"EMB-ZS-{v}"] = np.array([[z[v].argmax(1)]] * 5)
    P["EMB-ZS"] = P["EMB-ZS-" + s["emb_variant"]]
    T.append((y, g, P))

f1 = {m: np.array([[np.mean([f1_score(y, u, labels=range(K), average="macro", zero_division=0)
                             for u in rep]) for rep in P[m]] for y, _, P in T]) for m in T[0][2]}
acc = {m: np.mean([(P[m] == y).mean() for y, _, P in T]) for m in f1}
rows = list(csv.DictReader(open(R + "summary.csv", encoding="utf8")))
chk = [abs(float(r["macro_f1"]) - f1[r["name"]][list(TNO).index(r["table"]), int(r["kind"][-1])])
       for r in rows if r["kind"].startswith("method_rep")]
print(f"逐重复 F1 核对 {len(chk)} 个，最大差异 {max(chk):.2e}")
for m in f1:
    print(f"{m:12s} F1 {f1[m].mean():.4f} (p1 {f1[m][0].mean():.4f} p2 {f1[m][1].mean():.4f}) acc {acc[m]:.4f}")


def stats(y, g, p):
    u, gi = np.unique(g, return_inverse=True)
    q = p.reshape(-1, len(y))
    sup, tp, c = np.zeros((len(u), K)), np.zeros((len(u), len(q), K)), np.zeros((len(u), len(q), K))
    np.add.at(sup, (gi, y), 1)
    for j, x in enumerate(q):
        np.add.at(c, (gi, j, x), 1)
        h = x == y
        np.add.at(tp, (gi[h], j, y[h]), 1)
    return sup, tp.reshape(len(u), -1), c.reshape(len(u), -1)


def F(tp, c, sup):
    n = len(tp)
    d = c.reshape(n, -1, K) + sup[:, None]
    return np.where(d > 0, 2 * tp.reshape(n, -1, K) / np.maximum(d, 1e-9), 0).mean((1, 2))


rng = np.random.default_rng(99)      # 有意用与报告不同的种子
W, S = [], []
for y, g, _ in T:
    u, first = np.unique(g, return_index=True)
    c, w = y[first], np.zeros((B, len(u)))
    for k in range(K):
        ix = np.flatnonzero(c == k)
        w[:, ix] = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), size=B)
    W.append(w)
    S.append((rng.random((B, len(u))) < .5).astype(float))


def compare(a, b):
    bt = pm = ob = 0
    for (y, g, P), w, sw in zip(T, W, S):
        sh = (5, max(P[a].shape[1], P[b].shape[1]), len(y))
        sup, ta, ca = stats(y, g, np.broadcast_to(P[a], sh))
        _, tb, cb = stats(y, g, np.broadcast_to(P[b], sh))
        bt = bt + (F(w @ ta, w @ ca, w @ sup) - F(w @ tb, w @ cb, w @ sup)) / 2
        ss = sup.sum(0)[None]
        ob += (F(ta.sum(0)[None], ca.sum(0)[None], ss) - F(tb.sum(0)[None], cb.sum(0)[None], ss))[0] / 2
        dt, dc = sw @ (tb - ta), sw @ (cb - ca)
        pm = pm + (F(ta.sum(0) + dt, ca.sum(0) + dc, ss) - F(tb.sum(0) - dt, cb.sum(0) - dc, ss)) / 2
    d = f1[a] - f1[b]
    return dict(d=ob, lo=np.quantile(bt, .025), hi=np.quantile(bt, .975),
                p=((abs(pm) >= abs(ob) - 1e-12).sum() + 1) / (B + 1), per=d.mean(1), pos=int((d > 0).sum()))


H = dict(H1=("FED-S@4", "LOCAL-S@4"), H2=("FED-S@4", "EMB-ZS"), H3=("FED-SEMI@4", "FED-S@4"))
res = {h: compare(*v) for h, v in H.items()}
top = 0
for i, h in enumerate(sorted(res, key=lambda h: res[h]["p"])):
    top = max(top, min(1, res[h]["p"] * (3 - i)))
    res[h]["holm"] = top
for h, c in res.items():
    ok = c["d"] >= .02 and c["lo"] > 0 and c["holm"] < .05 and c["per"].min() > 0 and c["pos"] >= 8
    r = [x for x in rows if x["kind"] == "hypothesis" and x["name"] == h][0]
    print(f"{h} {H[h]} {c['d']:+.4f} [{c['lo']:+.4f},{c['hi']:+.4f}] holm {c['holm']:.4f} 两表 {c['per'].round(4)} "
          f"{c['pos']}/10 -> {ok} | 报告 {float(r['diff']):+.4f} [{float(r['ci_lo']):+.4f},{float(r['ci_hi']):+.4f}] "
          f"holm {float(r['holm_p']):.4f} {r['positive']} {r['passed']}")
    assert str(bool(ok)) == r["passed"]
better = max(("FED-S@4", "FED-SEMI@4"), key=lambda m: f1[m].mean())
for a, b in (("FED-S@4", "ENS-S@4"), ("FED-MIX", better), ("FED-S@4", "LLM-SMALL"), ("FED-S@4", "LLM-COT")):
    c = compare(a, b)
    print(f"{a} - {b} {c['d']:+.4f} [{c['lo']:+.4f},{c['hi']:+.4f}] {c['pos']}/10")
