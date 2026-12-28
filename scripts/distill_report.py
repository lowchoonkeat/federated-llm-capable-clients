"""Metrics, tests and decision rules of DISTILL_PLAN.md. Reads results_distill, writes
DISTILL.md and summary.csv. Usage: python scripts/distill_report.py
"""
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import control_two_call_report as CR
import distill as D

N_RESAMPLE = 10000
BOOT_SEED, PERM_SEED = 5400, 5401
METHODS = ("LLM-ZERO", "LLM-COT", "FED-ZERO", "FED-COT", "LOCAL-COT", "CEN-COT",
           "FUSE-FED", "FUSE-LOCAL", "FUSE-ZERO", "SUP")
TEST_CALLS = {"LLM-ZERO": 1, "LLM-COT": 2, "FUSE-FED": 2, "FUSE-LOCAL": 2, "FUSE-ZERO": 1}
# name, A, B, threshold on the mean difference A - B
HYPOTHESES = (("H1", "FED-COT", "LLM-COT", -0.02), ("H2", "FUSE-FED", "LLM-COT", 0.01),
              ("H3", "FED-COT", "LOCAL-COT", 0.02), ("H4", "FED-COT", "FED-ZERO", 0.02),
              ("H5", "FUSE-FED", "FUSE-LOCAL", 0.01))
TITLES = {"H1": "代替大模型（非劣）", "H2": "融合更准", "H3": "联邦有价值",
          "H4": "更好的伪标签有用", "H5": "融合的收益来自联邦"}


# ------------------------------------------------------------------ predictions
def predictions(name, selected, weights):
    """method -> int array (reps, units, n); units = 20 clients for LOCAL, else 1."""
    classes, y, _, _ = D.load_table(name)
    n, K = len(y), len(classes)
    llm = D.llm_probs_of(name)
    R = len(D.REPS)
    out = {}
    for m, key in (("LLM-ZERO", "ZERO"), ("LLM-COT", "COT128")):
        out[m] = np.tile(llm[key].argmax(1), (R, 1, 1))
    probs = {}
    for m in D.TRAINED:
        per_rep = [D.assemble([D.judge_path(name, m, f, r) for f in range(D.N_FOLDS)],
                              f"probs{selected[m]['rounds']}", n, K) for r in D.REPS]
        probs[m] = np.stack([p if p.ndim == 3 else p[None] for p in per_rep])
        out[m] = probs[m].argmax(-1)
    for m, base in D.FUSED.items():
        out[m] = D.fuse(probs[base], llm[D.FUSE_LLM[m]], weights[m]).argmax(-1)
    return out


# ------------------------------------------------------------------ statistics
def unit_stats(y, preds, groups, n_class):
    """preds (U, n). Per merchant group (one true class): class, support (G, C), and for each
    unit the true-positive and predicted counts, (G, U*C)."""
    uniq, g = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    G, U = len(uniq), len(preds)
    cls = np.zeros(G, dtype=np.int64)
    cls[g] = y
    assert np.array_equal(cls[g], y), "a merchant group has several classes"
    support = np.zeros((G, n_class))
    np.add.at(support, (g, y), 1)
    tp, count = np.zeros((G, U, n_class)), np.zeros((G, U, n_class))
    for u, p in enumerate(preds):
        np.add.at(count, (g, u, p), 1)
        np.add.at(tp, (g[p == y], u, y[p == y]), 1)
    return cls, support, tp.reshape(G, -1), count.reshape(G, -1)


def f1_of(tp, predicted, support, n_class):
    """tp, predicted: (B, U*C); support (B, C) -> macro-F1 (B, U)."""
    B = len(tp)
    tp = tp.reshape(B, -1, n_class)
    den = predicted.reshape(B, -1, n_class) + support[:, None, :]
    f = np.divide(2 * tp, den, out=np.zeros_like(den), where=den > 0)
    return f.mean(2)


def resamples(tables, n=N_RESAMPLE, seed=BOOT_SEED):
    """tables: [(y, groups)] -> per table (n, G) multiplicities, whole groups within class."""
    rng = np.random.default_rng(seed)
    out = []
    for y, groups in tables:
        uniq, g = np.unique(np.asarray(groups).astype(str), return_inverse=True)
        cls = np.zeros(len(uniq), dtype=np.int64)
        cls[g] = y
        out.append(CR.stratified_weights(cls, n, rng))
    return out


def swaps(tables, n=N_RESAMPLE, seed=PERM_SEED):
    rng = np.random.default_rng(seed)
    return [(rng.random((n, len(np.unique(np.asarray(g).astype(str))))) < 0.5).astype(float)
            for _, g in tables]


def bootstrap_diff(tables, preds_a, preds_b, weights, n_class):
    """preds_*: per table (reps, units, n). Paired bootstrap of mean(F1 a) - mean(F1 b);
    repetitions and clients share the same resample."""
    total = 0.0
    for (y, groups), a, b, w in zip(tables, preds_a, preds_b, weights):
        means = []
        for p in (a, b):
            _, support, tp, count = unit_stats(y, p.reshape(-1, len(y)), groups, n_class)
            means.append(f1_of(w @ tp, w @ count, w @ support, n_class).mean(1))
        total = total + means[0] - means[1]
    return total / len(tables)


def permutation_p(tables, preds_a, preds_b, swap, n_class):
    """Two-sided p: per merchant group, the two methods' predictions (all repetitions) are
    exchanged; with 20 clients each client is exchanged with the comparator."""
    total, obs = 0.0, 0.0
    for (y, groups), a, b, s in zip(tables, preds_a, preds_b, swap):
        shape = (a.shape[0], max(a.shape[1], b.shape[1]), len(y))
        a = np.broadcast_to(a, shape).reshape(-1, len(y))
        b = np.broadcast_to(b, shape).reshape(-1, len(y))
        _, support, tpa, ca = unit_stats(y, a, groups, n_class)
        _, _, tpb, cb = unit_stats(y, b, groups, n_class)
        one = np.ones((1, len(support)))
        ta, pa, sup = one @ tpa, one @ ca, one @ support
        tb, pb = one @ tpb, one @ cb
        obs += float(f1_of(ta, pa, sup, n_class).mean() - f1_of(tb, pb, sup, n_class).mean())
        dt, dp = s @ (tpb - tpa), s @ (cb - ca)
        sup = np.repeat(sup, len(s), axis=0)
        total = total + (f1_of(ta + dt, pa + dp, sup, n_class).mean(1)
                         - f1_of(tb - dt, pb - dp, sup, n_class).mean(1))
    total, obs = total / len(tables), obs / len(tables)
    return float(((np.abs(total) >= abs(obs) - 1e-12).sum() + 1) / (len(total) + 1))


def passes(h, threshold, diff, lo, holm_p, per_table):
    """-> list of failed conditions (empty = passed)."""
    if h == "H1":
        checks = (("CI 下限 <= -0.02", lo > threshold), ("有一表差 <= -0.02", min(per_table) > threshold))
    else:
        checks = ((f"平均差 < +{threshold}", diff >= threshold), ("CI 下限 <= 0", lo > 0),
                  ("Holm p >= 0.05", holm_p < 0.05), ("有一表差 <= 0", min(per_table) > 0))
    return [s for s, ok in checks if not ok]


def conclusions(ok):
    """ok: H -> bool."""
    out = []
    if ok["H1"] and ok["H3"]:
        out.append("H1 且 H3 过：可说联邦小模型在推理时可代替大模型（合成数据上）。")
    if ok["H2"] and ok["H5"]:
        out.append("H2 且 H5 过：可说联邦训练提高了大模型的准确率（合成数据上）。")
    if ok["H2"] and not ok["H5"]:
        out.append("H2 过而 H5 不过：收益来自小模型融合，不能归功于联邦。")
    if [h for h in ok if ok[h]] == ["H3"]:
        out.append("只有 H3 过：联邦优于单独训练，但不如直接用大模型；在能本地运行大模型时，联邦训练不值得。")
    if ok["H4"]:
        out.append("H4 通过：单独看它只说明伪标签质量重要。")
    return out or ["没有任何一条事先定下的结论规则适用。"]


# ------------------------------------------------------------------ report
def md(head, rows):
    return CR.table_md(head, rows)


def main():
    s = D.verify_frozen()
    selected, weights = s["selected"], s["weights"]
    info = {n: D.load_table(n) for n in D.JUDGE}
    classes = info[D.JUDGE[0]][0]
    assert all(info[n][0] == classes for n in D.JUDGE)
    K = len(classes)
    tables = [(info[n][1], info[n][3]) for n in D.JUDGE]
    P = [predictions(n, selected, weights) for n in D.JUDGE]

    f1, acc = {}, {}            # (table index, method) -> (reps,) means over units
    for t, (y, _) in enumerate(tables):
        for m in METHODS:
            p = P[t][m]
            f1[t, m] = np.array([np.mean([CR.scores(y, u, K)[0] for u in rep]) for rep in p])
            acc[t, m] = (p == y).mean(axis=(1, 2))

    W, S = resamples(tables), swaps(tables)

    def compare(a, b):
        pa, pb = [p[a] for p in P], [p[b] for p in P]
        boot = bootstrap_diff(tables, pa, pb, W, K)
        per = [float((f1[t, a] - f1[t, b]).mean()) for t in range(2)]
        rep = (f1[0, a] - f1[0, b] + f1[1, a] - f1[1, b]) / 2
        return dict(diff=float(np.mean(per)), per=per, rep=rep.tolist(),
                    rep_table=[(f1[t, a] - f1[t, b]).tolist() for t in range(2)],
                    lo=float(np.quantile(boot, .025)), hi=float(np.quantile(boot, .975)),
                    p=permutation_p(tables, pa, pb, S, K))

    H = {h: compare(a, b) for h, a, b, _ in HYPOTHESES}
    family = [h for h, *_ in HYPOTHESES if h != "H1"]
    for h, v in zip(family, CR.holm([H[h]["p"] for h in family])):
        H[h]["holm"] = float(v)
    for h, _, _, thr in HYPOTHESES:
        c = H[h]
        c["failed"] = passes(h, thr, c["diff"], c["lo"], c.get("holm"), c["per"])
    ok = {h: not H[h]["failed"] for h in H}

    mean_f1 = {m: float((f1[0, m].mean() + f1[1, m].mean()) / 2) for m in METHODS}
    mean_acc = {m: float((acc[0, m].mean() + acc[1, m].mean()) / 2) for m in METHODS}

    L = ["# 更好的伪标签 + 联邦训练：结果", "",
         f"按 DISTILL_PLAN.md（冻结方案）。只用合成数据；模型 qwen3。selected.json 冻结于 {s['frozen_at']}。",
         f"src 哈希 `{s['hashes']['src']}` 与 results_v4/code_sha.txt 一致。", "",
         "## 结论（按事先定下的规则）", ""]
    L += ["- " + c for c in conclusions(ok)] + [""]

    L += ["## 判定", "", "差 = A − B，Macro-F1（15 类），两表平均。95% CI 与 p：按商户组，10000 次（种子 5400 / 5401）。"
          "H1 不作 Holm。", ""]
    L += md(["假设", "A − B", "差", "95% CI", "p", "Holm p", "lt_k1 差", "lt_k2 差", "重复 0/1/2 的差", "判定"],
            [[f"{h} {TITLES[h]}", f"{a} − {b}", f"{H[h]['diff']:+.4f}",
              f"[{H[h]['lo']:+.4f}, {H[h]['hi']:+.4f}]", f"{H[h]['p']:.4f}",
              f"{H[h]['holm']:.4f}" if "holm" in H[h] else "不适用",
              f"{H[h]['per'][0]:+.4f}", f"{H[h]['per'][1]:+.4f}",
              " / ".join(f"{v:+.4f}" for v in H[h]["rep"]),
              "过" if ok[h] else "不过（" + "、".join(H[h]["failed"]) + "）"]
             for h, a, b, _ in HYPOTHESES])
    L += md(["假设", "lt_k1 重复 0/1/2", "lt_k2 重复 0/1/2"],
            [[h] + [" / ".join(f"{v:+.4f}" for v in H[h]["rep_table"][t]) for t in range(2)] for h in H])

    L += ["## 各方法", "", "3 次重复平均；LOCAL-COT 与 FUSE-LOCAL 为 20 个客户端平均。", ""]
    L += md(["方法", "Macro-F1 lt_k1", "Macro-F1 lt_k2", "Macro-F1 平均", "Acc lt_k1", "Acc lt_k2",
             "Acc 平均", "测试时每条大模型调用"],
            [[m] + [f"{f1[t, m].mean():.4f}" for t in (0, 1)] + [f"{mean_f1[m]:.4f}"]
             + [f"{acc[t, m].mean():.4f}" for t in (0, 1)] + [f"{mean_acc[m]:.4f}", TEST_CALLS.get(m, 0)]
             for m in METHODS])

    L += ["## 伪标签准确率（全表，大模型的标签对真实标签）", ""]
    rows = []
    for name in (D.DEV,) + D.JUDGE:
        c, y, _, _ = D.load_table(name)
        llm = D.llm_probs_of(name)
        for key in ("ZERO", "COT128"):
            f, a, _ = CR.scores(y, llm[key].argmax(1), len(c))
            rows.append([name, key, f"{a:.4f}", f"{f:.4f}"])
    L += md(["表", "伪标签", "Accuracy", "Macro-F1"], rows)

    tpath = D.OUT / "timing.json"
    if tpath.exists():
        t = json.loads(tpath.read_text(encoding="utf8"))
        L += ["## 每条推理耗时（本机）", "",
              f"设备 {t['device']}，batch {t['batch']}，lt_k1 中 {t['n']} 条，绕过缓存，不含模型加载。", "",
              f"- LLM-COT（两次调用）：{t['llm_cot_ms']:.1f} ms/条",
              f"- 小模型（MiniLM 编码 + MLP）：{t['slm_ms']:.3f} ms/条", ""]

    L += ["## 开发集上的选择（lt_dev，16 类，5 折，重复 0）", ""]
    L += md(["方法", "lr", "轮数", "融合 w"],
            [[m, f"{v['lr']:g}", v["rounds"], ""] for m, v in selected.items()]
            + [[m, "同 " + base, "", weights[m]] for m, base in D.FUSED.items()])
    L += md(["方法", "lr"] + [f"{r} 轮" for r in D.ROUNDS],
            [[m, f"{lr:g}"] + [f"{next(x['f1'] for x in s['dev_scores'] if (x['method'], x['lr'], x['rounds']) == (m, lr, r)):.4f}"
                               for r in D.ROUNDS] for m in D.TRAINED for lr in D.LRS])
    L += md(["融合方法", "w", "Macro-F1"],
            [[x["method"], x["w"], f"{x['f1']:.4f}"] for x in s["dev_fuse_scores"]])
    L += [f"lt_dev 上大模型直接分类的 Macro-F1：" +
          "，".join(f"{k} {v:.4f}" for k, v in s["dev_llm_f1"].items()), ""]

    L += ["## 数据", ""]
    rows = []
    for i, c in enumerate(classes):
        row = [c]
        for n in D.JUDGE:
            _, y, _, g = info[n]
            row += [int((y == i).sum()), len(set(g[y == i]))]
        rows.append(row)
    rows.append(["合计"] + [v for n in D.JUDGE for v in (len(info[n][1]), len(set(info[n][3])))])
    L += md(["类别", "lt_k1 条数", "lt_k1 组数", "lt_k2 条数", "lt_k2 组数"], rows)

    L += ["## 局限", "",
          "- 一个大模型、一个合成来源；商户组由文字归一化得到，新旧表之间可能仍有同一品牌的不同写法。",
          "- COT128 是在 lt_j1/lt_j2 上看到好成绩后才选用的；k1/k2 是新的商户组，但属同一生成器。",
          "- lt_dev 是以往的开发集。客户端是模拟的；训练阶段仍需每个客户端能运行大模型来打标签。",
          "- 结论不能推到真实数据。", ""]
    (D.OUT / "DISTILL.md").write_text("\n".join(L), encoding="utf8")

    with open(D.OUT / "summary.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "table", "name", "macro_f1", "accuracy", "diff", "ci_lo", "ci_hi", "p",
                    "holm_p", "passed"])
        for t, n in enumerate(D.JUDGE):
            for m in METHODS:
                for r in D.REPS:
                    w.writerow(["method_rep%d" % r, n, m, f1[t, m][r], acc[t, m][r]] + [""] * 6)
        for m in METHODS:
            w.writerow(["method", "mean", m, mean_f1[m], mean_acc[m]] + [""] * 6)
        for h in H:
            c = H[h]
            w.writerow(["hypothesis", "mean", h, "", "", c["diff"], c["lo"], c["hi"], c["p"],
                        c.get("holm", ""), ok[h]])
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
