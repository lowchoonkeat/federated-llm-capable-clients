"""独立重算 results_server_gen 的判定（不导入 server_gen*.py / partial*.py / distill*.py）。写于看到任何 SYN 成绩之前。"""
import csv
import glob
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

R, Q, K, B = "results_server_gen/", "results_partial/", 14, 10000
s = json.load(open(R + "selected.json", encoding="utf8"))
ps = json.load(open(Q + "selected.json", encoding="utf8"))["selected"]

# 重新选设置
rows = s["dev_scores"]
assert len(rows) == 20
key = lambda r: (-round(r["f1"], 12), r["rounds"], r["lr"], r["prompt"])
best = {p: min((r for r in rows if r["prompt"] == p), key=key) for p in ("G1", "G2")}
assert min(rows, key=key)["prompt"] == s["prompt"]
for p, b in best.items():
    assert (b["lr"], b["rounds"]) == (s["per_prompt"][p]["lr"], s["per_prompt"][p]["rounds"]), p
print("选中", s["prompt"], best)

# 从原始输出重新清理、去重，与存档的生成数据比较
def clean(text, ended):
    x = text.split("\n") if ended else text.rstrip().split("\n")[:-1]
    x = [re.sub(r"^(?:\d+[.)]|[-*•])\s+", "", v.strip()).strip() for v in x]
    return [v for v in x if v]


seeds = set()
for p in ("G1", "G2"):
    for r in range(5):
        got = {}
        for c in range(10):
            raw = json.load(open(f"{R}llm/raw_{p}_r{r}_c{c}.json", encoding="utf8"))
            assert raw["seed"] == 8000 + 1000 * (p == "G2") + 100 * r + c
            seeds.add(raw["seed"])
            for o in raw["outputs"]:
                got.setdefault(o["class"], []).extend(clean(o["text"], o["ended"]))
        want = json.load(open(f"{R}llm/syn_{p}_r{r}.json", encoding="utf8"))
        assert len(got) == 16 and got.keys() == want.keys()
        for k, v in got.items():
            low, keep = set(), []
            for x in v:
                if x.lower() not in low:
                    low.add(x.lower())
                    keep.append(x)
            assert keep[:200] == want[k] and len(want[k]) >= 30, (p, r, k)
assert len(seeds) == 100 and len(glob.glob(R + "llm/raw_*.json")) == 100
print("100 份原始输出重新清理后与训练数据完全一致")

T = []
for t in ("lt_p1", "lt_p2"):
    d = pd.read_csv(f"{Q}tables/{t}.csv", keep_default_na=False)
    cl = sorted(d.label.unique())
    y, g, n = d.label.map(cl.index).to_numpy(), d.group.to_numpy().astype(str), len(d)
    prob = {}

    def fed(m, r):
        full, seen = np.full((n, K), np.nan), np.zeros(n)
        for f in range(5):
            z = np.load(f"{Q}preds/judge_{t}_FED-S_m{m}_f{f}_r{r}.npz")
            full[z["idx"]] = z[f"probs{ps['FED-S']['rounds']}"]
            seen[z["idx"]] += 1
        assert (seen == 1).all()
        return full

    for m in (20, 10, 4, 2):
        prob[f"FED-S@{m}"] = np.stack([fed(m, r) for r in range(5)])
    for p in ("G1", "G2"):
        fs = [sorted(glob.glob(f"{R}preds/*{t}*{p}*r{r}*.npz")) for r in range(5)]
        assert all(len(x) == 1 for x in fs), fs
        prob[f"SYN-{p}"] = np.stack([np.load(x[0])[f"probs{s['per_prompt'][p]['rounds']}"] for x in fs]).astype(float)
        assert prob[f"SYN-{p}"].shape == (5, n, K)
    prob["SYN-CLS"] = prob["SYN-" + s["prompt"]]
    prob["FUSE"] = (prob["FED-S@4"] + prob["SYN-CLS"]) / 2
    z = np.load(f"{Q}preds/judge_{t}_EMB-ZS.npz")
    prob["EMB-ZS"] = np.stack([z["c"]] * 5)
    T.append((y, g, {k: v.argmax(-1) for k, v in prob.items()}))

f1 = {m: np.array([[f1_score(y, x, labels=range(K), average="macro", zero_division=0) for x in P[m]]
                   for y, _, P in T]) for m in T[0][2]}
for m in f1:
    print(f"{m:9s} F1 {f1[m].mean():.4f} 两表 {f1[m].mean(1).round(4)} acc {np.mean([(P[m] == y).mean() for y, _, P in T]):.4f}")


def stats(y, g, p):
    u, gi = np.unique(g, return_inverse=True)
    sup, tp, c = np.zeros((len(u), K)), np.zeros((len(u), 5, K)), np.zeros((len(u), 5, K))
    np.add.at(sup, (gi, y), 1)
    for j, x in enumerate(p):
        np.add.at(c, (gi, j, x), 1)
        h = x == y
        np.add.at(tp, (gi[h], j, y[h]), 1)
    return sup, tp.reshape(len(u), -1), c.reshape(len(u), -1)


def F(tp, c, sup):
    d = c.reshape(len(c), 5, K) + sup[:, None]
    return np.where(d > 0, 2 * tp.reshape(len(tp), 5, K) / np.maximum(d, 1e-9), 0).mean((1, 2))


rng = np.random.default_rng(99)      # 有意用与报告不同的种子
W, S = [], []
for y, g, _ in T:
    u, first = np.unique(g, return_index=True)
    w = np.zeros((B, len(u)))
    for k in range(K):
        ix = np.flatnonzero(y[first] == k)
        w[:, ix] = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), size=B)
    W.append(w)
    S.append((rng.random((B, len(u))) < .5).astype(float))


def compare(a, b):
    bt = pm = ob = 0
    for (y, g, P), w, sw in zip(T, W, S):
        sup, ta, ca = stats(y, g, P[a])
        _, tb, cb = stats(y, g, P[b])
        ss = sup.sum(0)[None]
        bt = bt + (F(w @ ta, w @ ca, w @ sup) - F(w @ tb, w @ cb, w @ sup)) / 2
        ob += (F(ta.sum(0)[None], ca.sum(0)[None], ss) - F(tb.sum(0)[None], cb.sum(0)[None], ss))[0] / 2
        dt, dc = sw @ (tb - ta), sw @ (cb - ca)
        pm = pm + (F(ta.sum(0) + dt, ca.sum(0) + dc, ss) - F(tb.sum(0) - dt, cb.sum(0) - dc, ss)) / 2
    d = f1[a] - f1[b]
    assert abs(ob - d.mean()) < 1e-9
    return dict(d=ob, lo=np.quantile(bt, .025), hi=np.quantile(bt, .975), per=d.mean(1),
                p=((abs(pm) >= abs(ob) - 1e-12).sum() + 1) / (B + 1), pos=int((d > 0).sum()))


c = compare("FED-S@4", "SYN-CLS")
ok = c["d"] >= .02 and c["lo"] > 0 and c["p"] < .05 and c["per"].min() > 0 and c["pos"] >= 8
print("V1", c, "过" if ok else ("不过，生成数据更好" if c["hi"] < 0 else "不过，无证据联邦更好"))
for a, b in (("FUSE", "SYN-CLS"), ("FUSE", "FED-S@4"), ("SYN-CLS", "EMB-ZS"),
             ("FED-S@20", "SYN-CLS"), ("FED-S@10", "SYN-CLS"), ("FED-S@2", "SYN-CLS")):
    x = compare(a, b)
    print(f"{a} - {b} {x['d']:+.4f} [{x['lo']:+.4f},{x['hi']:+.4f}] {x['pos']}/10")
for r in csv.DictReader(open(R + "summary.csv", encoding="utf8")):
    if r["kind"] == "hypothesis":
        print("报告", r)
        assert str(bool(ok)) == r["passed"] and abs(float(r["diff"]) - c["d"]) < 1e-6
