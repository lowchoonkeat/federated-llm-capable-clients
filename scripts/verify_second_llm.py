"""独立重算 results_second_llm 的判定（不导入项目脚本）。写于看到任何第二个大模型成绩之前。"""
import csv
import glob
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

R, Q, K, B = "results_second_llm/", "results_partial/", 14, 10000
TNO = {"lt_p1": 1, "lt_p2": 2}
s = json.load(open(R + "selected.json", encoding="utf8"))
ps = json.load(open(Q + "selected.json", encoding="utf8"))["selected"]
rows = s["dev_scores"]
key = lambda r: (-round(r["f1"], 12), r["rounds"], r["lr"], r["prompt"])
BULLET = r"^(?:\d+[.)]|[-*•])\s+"


def clean(text, ended):
    x = text.split("\n") if ended else text.rstrip().split("\n")[:-1]
    x = [re.sub(BULLET, "", v.strip()).strip() for v in x]
    return [v for v in x if v]


failed, seeds = set(), set()
for p in ("G1", "G2"):
    for r in range(5):
        got = {}
        for c in range(10):
            raw = json.load(open(f"{R}llm/raw_{p}_r{r}_c{c}.json", encoding="utf8"))
            assert raw["seed"] == 8000 + 1000 * (p == "G2") + 100 * r + c
            seeds.add(raw["seed"])
            for o in raw["outputs"]:
                got.setdefault(o["class"], []).extend(clean(o["text"], o["ended"]))
        assert len(got) == 16
        new = {}
        for k, v in got.items():
            low, keep = set(), []
            for x in v:
                if x.lower() not in low:
                    low.add(x.lower())
                    keep.append(x)
            new[k] = keep[:200]
        if min(map(len, new.values())) < 30:
            failed.add(p)
            print("失败", p, r, {k: len(v) for k, v in new.items() if len(v) < 30})
        else:
            assert new == json.load(open(f"{R}llm/syn_{p}_r{r}.json", encoding="utf8")), (p, r)
assert len(seeds) == 100
assert set(s["failed"]) == failed
print("100 份原始输出重新清理后与训练数据完全一致；失败的提示:", failed or "无")
ok_prompts = [p for p in ("G1", "G2") if p not in failed]
assert len(rows) == 28 * len(ok_prompts)
best = {p: min((r for r in rows if r["prompt"] == p), key=key) for p in ok_prompts}
for p, b in best.items():
    assert (b["lr"], b["rounds"]) == (s["per_prompt"][p]["lr"], s["per_prompt"][p]["rounds"])
syn = min(rows, key=key)["prompt"] if rows else None
assert syn == s["prompt"]
print("选中", syn, best)


def capable(t, f, r, m):
    return np.sort(np.random.default_rng([7400, TNO[t], f, r]).permutation(20)[:m])


T = []
for t in TNO:
    d = pd.read_csv(f"{Q}tables/{t}.csv", keep_default_na=False)
    cl = sorted(d.label.unique())
    y, g, n = d.label.map(cl.index).to_numpy(), d.group.to_numpy().astype(str), len(d)

    def pooled(method, m_file, r, pick=None):
        full, seen = None, np.zeros(n)
        for f in range(5):
            z = np.load(f"{R}preds/judge_{t}_{method}_m{m_file}_f{f}_r{r}.npz")
            old = np.load(f"{Q}preds/judge_{t}_{method}_m{m_file}_f{f}_r{r}.npz")
            assert np.array_equal(z["idx"], old["idx"]) and np.array_equal(z["client"], old["client"])
            assert list(z["client"]) == list(capable(t, f, r, m_file))
            p = z[f"probs{ps[method]['rounds']}"].astype(float)
            if pick:
                order = list(z["client"])
                p = p[[order.index(k) for k in capable(t, f, r, pick)]]
            p = p if p.ndim == 3 else p[None]
            full = np.full((len(p), n, K), np.nan) if full is None else full
            full[:, z["idx"]] = p
            seen[z["idx"]] += 1
        assert (seen == 1).all()
        return full

    fed = {m: np.stack([pooled("FED-S", m, r) for r in range(5)]) for m in (20, 10, 4, 2)}
    P = {f"FED-S@{m}": v.argmax(-1) for m, v in fed.items()}
    for m in (10, 4, 2):
        q = [pooled("LOCAL-S", 10, r, m) for r in range(5)]
        P[f"LOCAL-S@{m}"] = np.stack([x.argmax(-1) for x in q])
        P[f"ENS-S@{m}"] = np.stack([x.mean(0).argmax(-1)[None] for x in q])
    P["EMB-ZS"] = np.array([[np.load(f"{R}preds/judge_{t}_EMB-ZS.npz")["c"].argmax(1)]] * 5)
    for a, k in (("LLM-COT", "COT128"), ("LLM-ZERO", "ZERO")):
        P[a] = np.array([[np.load(f"{R}llm/{t}_{k}.npz")["probs"].argmax(1)]] * 5)
    if syn:
        x = np.stack([np.load(f"{R}preds/judge_{t}_SYN-{syn}_r{r}.npz")[f"probs{best[syn]['rounds']}"]
                      for r in range(5)]).astype(float)
        P["SYN-CLS"] = x.argmax(-1)[:, None]
        P["FUSE"] = (fed[4][:, 0] + x).argmax(-1)[:, None]
    T.append((y, g, P))

f1 = {m: np.array([[np.mean([f1_score(y, u, labels=range(K), average="macro", zero_division=0)
                             for u in rep]) for rep in P[m]] for y, _, P in T]) for m in T[0][2]}
rep = list(csv.DictReader(open(R + "summary.csv", encoding="utf8")))
chk = [abs(float(r["macro_f1"]) - f1[r["name"]][list(TNO).index(r["table"]), int(r["kind"][-1])])
       for r in rep if r["kind"].startswith("method_rep") and r["name"] in f1]
print(f"逐重复 F1 核对 {len(chk)} 个，最大差异 {max(chk):.2e}")
assert max(chk) < 1e-9
for m in f1:
    print(f"{m:11s} F1 {f1[m].mean():.4f} 两表 {f1[m].mean(1).round(4)} acc {np.mean([(P[m] == y).mean() for y, _, P in T]):.4f}")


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


H = dict(W1=("FED-S@4", "LOCAL-S@4"), W2=("FED-S@4", "EMB-ZS"), W3=("FED-S@4", "SYN-CLS"))
res = {h: compare(*v) for h, v in H.items() if v[1] in f1}
pv = {h: res[h]["p"] if h in res else 1.0 for h in H}
top = 0
for i, h in enumerate(sorted(pv, key=pv.get)):
    top = max(top, min(1, pv[h] * (3 - i)))
    if h in res:
        res[h]["holm"] = top
for h, c in res.items():
    ok = c["d"] >= .02 and c["lo"] > 0 and c["holm"] < .05 and c["per"].min() > 0 and c["pos"] >= 8
    r = [x for x in rep if x["kind"] == "hypothesis" and x["name"] == h][0]
    print(f"{h} {H[h]} {c['d']:+.4f} [{c['lo']:+.4f},{c['hi']:+.4f}] holm {c['holm']:.4f} 两表 {c['per'].round(4)} "
          f"{c['pos']}/10 -> {ok} | 报告 {float(r['diff']):+.4f} [{float(r['ci_lo']):+.4f},{float(r['ci_hi']):+.4f}] "
          f"holm {float(r['holm_p']):.4f} {r['positive']} {r['passed']}")
    assert str(bool(ok)) == r["passed"]
