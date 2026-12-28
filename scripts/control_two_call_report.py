"""Scores and decision rule of CONTROL_PLAN.md. Reads results_control/preds, writes
results_control/CONTROL.md and summary.csv. This is the only place true labels are used.
Usage: python scripts/control_two_call_report.py
"""
import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import control_two_call as C

OUT = C.OUT
PRIMARY = ("COT24", "REWRITE", "REVIEW", "REORDER")
SECONDARY = ("COT128", "SHAM", "ZERO")
N_RESAMPLE = 10000
BOOT_SEED, PERM_SEED = 4200, 4201
MIN_DIFF, ALPHA = 0.02, 0.05
N_CLASS = 16


def group_stats(y, pred, groups, n_class=N_CLASS):
    """Per merchant group (one true class each): true class, size, correct count,
    predicted-class counts."""
    uniq, g = np.unique(np.asarray(groups), return_inverse=True)
    G = len(uniq)
    cls = np.zeros(G, dtype=np.int64)
    cls[g] = y
    assert np.array_equal(cls[g], y), "a merchant group has several classes"
    size = np.bincount(g, minlength=G)
    tp = np.bincount(g, weights=(np.asarray(pred) == y), minlength=G)
    count = np.zeros((G, n_class))
    np.add.at(count, (g, pred), 1)
    return cls, size, tp, count


def class_f1(tp, predicted, support):
    den = predicted + support
    return np.divide(2 * tp, den, out=np.zeros_like(den, dtype=float), where=den > 0)


def totals(w, cls, size, tp, count):
    """w: (B, G) group weights -> per-class (tp, predicted, support), each (B, n_class)."""
    onehot = np.eye(count.shape[1])[cls]
    return w @ (onehot * tp[:, None]), w @ count, w @ (onehot * size[:, None])


def stratified_weights(cls, n, rng):
    """Resample whole groups with replacement inside each class: (n, G) multiplicities."""
    w = np.zeros((n, len(cls)))
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n)
    return w


def bootstrap_diff(tables, n=N_RESAMPLE, seed=BOOT_SEED, n_class=N_CLASS):
    """tables: [(y, pred_a, pred_b, groups)]. Bootstrap of mean-over-tables Macro-F1(a-b)."""
    rng = np.random.default_rng(seed)
    total = np.zeros(n)
    for y, a, b, groups in tables:
        cls, size, tpa, ca = group_stats(y, a, groups, n_class)
        _, _, tpb, cb = group_stats(y, b, groups, n_class)
        w = stratified_weights(cls, n, rng)
        fa = class_f1(*totals(w, cls, size, tpa, ca)).mean(1)
        fb = class_f1(*totals(w, cls, size, tpb, cb)).mean(1)
        total += fa - fb
    return total / len(tables)


def permutation_p(tables, n=N_RESAMPLE, seed=PERM_SEED, n_class=N_CLASS):
    """Two-sided p: the two methods' predictions are exchanged per merchant group."""
    rng = np.random.default_rng(seed)
    total, obs = np.zeros(n), 0.0
    for y, a, b, groups in tables:
        cls, size, tpa, ca = group_stats(y, a, groups, n_class)
        _, _, tpb, cb = group_stats(y, b, groups, n_class)
        one = np.ones((1, len(cls)))
        ta, pa, s = totals(one, cls, size, tpa, ca)
        tb, pb, _ = totals(one, cls, size, tpb, cb)
        obs += float(class_f1(ta, pa, s).mean() - class_f1(tb, pb, s).mean())
        swap = (rng.random((n, len(cls))) < 0.5).astype(float)
        dt, dp, _ = totals(swap, cls, size, tpb - tpa, cb - ca)
        total += (class_f1(ta + dt, pa + dp, s).mean(1) - class_f1(tb - dt, pb - dp, s).mean(1))
    total, obs = total / len(tables), obs / len(tables)
    return float(((np.abs(total) >= abs(obs) - 1e-12).sum() + 1) / (n + 1))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def scores(y, pred, n_class=N_CLASS):
    cm = np.zeros((n_class, n_class))
    np.add.at(cm, (y, pred), 1)
    f = class_f1(np.diag(cm), cm.sum(0), cm.sum(1))
    return float(f.mean()), float((pred == y).mean()), f


def table_md(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def main():
    from transformers import AutoTokenizer
    from src import data as D
    from src.llm import MODELS
    sha = C.check_sha()
    tok = AutoTokenizer.from_pretrained(MODELS["qwen3"])

    T, P, Z = {}, {}, {}
    for name in C.TABLES:
        t = D.load_table(name)
        classes = sorted(t["label"].unique())
        y = t["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
        T[name] = (classes, y, t["group"].astype(str).to_numpy(), t["text"].astype(str).tolist())
        for m in C.METHODS:
            z = dict(np.load(OUT / "preds" / f"{name}_{m}.npz"))
            assert z["probs"].shape == (len(y), N_CLASS)
            assert np.array_equal(z["pred"], z["probs"].argmax(1))
            Z[name, m], P[name, m] = z, z["pred"]

    S, gen_rate = {}, {}
    for name in C.TABLES:
        for m in C.METHODS:
            S[name, m] = scores(T[name][1], P[name, m])
            if "generated" in Z[name, m]:
                gen = [str(g) for g in Z[name, m]["generated"]]
                limit = 128 if m == "COT128" else 24
                n_tok = np.array([len(x) for x in tok(gen, add_special_tokens=False).input_ids])
                gen_rate[name, m] = (np.mean([not g for g in gen]), np.mean(n_tok >= limit),
                                     np.mean(n_tok >= limit - 1))

    mean_f1 = {m: np.mean([S[n, m][0] for n in C.TABLES]) for m in C.METHODS}
    mean_acc = {m: np.mean([S[n, m][1] for n in C.TABLES]) for m in C.METHODS}

    comp = {}
    for m in PRIMARY + SECONDARY:
        tables = [(T[n][1], P[n, "NOTE"], P[n, m], T[n][2]) for n in C.TABLES]
        boot = bootstrap_diff(tables)
        per = [S[n, "NOTE"][0] - S[n, m][0] for n in C.TABLES]
        comp[m] = dict(diff=float(np.mean(per)), per=per, lo=float(np.quantile(boot, .025)),
                       hi=float(np.quantile(boot, .975)), p=permutation_p(tables))
    for m, h in zip(PRIMARY, holm([comp[m]["p"] for m in PRIMARY])):
        c = comp[m]
        c["holm"] = float(h)
        c["fail"] = [s for s, bad in (
            ("平均差 < +0.02", not c["diff"] >= MIN_DIFF), ("CI 下限 <= 0", not c["lo"] > 0),
            ("Holm p >= 0.05", not h < ALPHA), ("有一表差 <= 0", not min(c["per"]) > 0)) if bad]

    failed = [m for m in PRIMARY if comp[m]["fail"]]
    L = ["# 对照实验结果：写备注 与 不写备注的两次调用", "",
         "按 CONTROL_PLAN.md（冻结方案）。数据：lt_j1（%d 条）、lt_j2（%d 条）合成数据全表；模型 qwen3，贪心解码。"
         % (len(T["lt_j1"][1]), len(T["lt_j2"][1])),
         f"src 哈希（FROZEN 口径）`{sha}` 与 results_v4/code_sha.txt 一致。", "", "## 判定", ""]
    if failed:
        L += ["**未通过**。不满足全部条件的主要对照：" +
              "；".join(f"{m}（{'、'.join(comp[m]['fail'])}）" for m in failed) + "。",
              "按方案：不得称提升来自备注，方向 1 按现在的写法不成立。不换提示重跑。", ""]
    else:
        L += ["**通过**：COT24、REWRITE、REVIEW、REORDER 四项全部满足条件，按方案可继续方向 1。", ""]

    L += ["## 主要指标（两表平均）", ""]
    L += table_md(["方法", "Macro-F1 lt_j1", "Macro-F1 lt_j2", "Macro-F1 平均", "Acc lt_j1",
                   "Acc lt_j2", "Acc 平均"],
                  [[m] + [f"{S[n, m][0]:.4f}" for n in C.TABLES] + [f"{mean_f1[m]:.4f}"] +
                   [f"{S[n, m][1]:.4f}" for n in C.TABLES] + [f"{mean_acc[m]:.4f}"] for m in C.METHODS])

    L += ["## 主要对照（差 = NOTE − 对照，Macro-F1）", "",
          "95% CI：按商户组整组、每表每类内分层、配对重抽样 10000 次（种子 4200）。p：按商户组随机交换，双侧，10000 次（种子 4201）。", ""]
    L += table_md(["对照", "平均差", "95% CI", "p", "Holm p", "lt_j1 差", "lt_j2 差", "判定"],
                  [[m, f"{c['diff']:+.4f}", f"[{c['lo']:+.4f}, {c['hi']:+.4f}]", f"{c['p']:.4f}",
                    f"{c['holm']:.4f}", f"{c['per'][0]:+.4f}", f"{c['per'][1]:+.4f}",
                    "不满足" if c["fail"] else "满足"] for m, c in ((m, comp[m]) for m in PRIMARY)])

    L += ["## 次要对照与参考（不参与判定，p 未做多重校正）", ""]
    L += table_md(["对照", "平均差", "95% CI", "p", "lt_j1 差", "lt_j2 差"],
                  [[m, f"{c['diff']:+.4f}", f"[{c['lo']:+.4f}, {c['hi']:+.4f}]", f"{c['p']:.4f}",
                    f"{c['per'][0]:+.4f}", f"{c['per'][1]:+.4f}"]
                   for m, c in ((m, comp[m]) for m in SECONDARY)])
    if mean_f1["COT128"] >= mean_f1["NOTE"]:
        L += ["COT128 的平均 Macro-F1 不低于 NOTE：按方案只能说备注更省 token，不能说更准。", ""]
    else:
        L += ["COT128 的平均 Macro-F1 低于 NOTE（COT128 不参与判定）。", ""]
    L += [f"SHAM（错配备注）平均 Macro-F1 {mean_f1['SHAM']:.4f}，NOTE {mean_f1['NOTE']:.4f}，"
          f"ZERO {mean_f1['ZERO']:.4f}。方案未给“接近”定阈值，此处只列数值。", ""]

    L += ["## 空输出与达到 token 上限", "",
          "达到上限 = 输出重新分词后 token 数 >= 上限（24 或 128），为近似值（缓存只存去首尾空白后的文字）；"
          "最后一列用 >= 上限−1 作为较宽的估计。REVIEW、REORDER、ZERO 不生成文字。SHAM 的文字是 donor 行的 NOTE 备注。", ""]
    L += table_md(["表", "方法", "空输出率", "达到上限", ">= 上限−1"],
                  [[n, m] + [f"{v:.2%}" for v in gen_rate[n, m]]
                   for n in C.TABLES for m in C.METHODS if (n, m) in gen_rate])

    L += ["## NOTE 与各对照的互相纠正（条数）", "",
          "“NOTE 对对照错” 与 “对照对 NOTE 错”。", ""]
    rows = []
    for m in C.METHODS:
        if m == "NOTE":
            continue
        cells = [m]
        for n in C.TABLES:
            a, b = P[n, "NOTE"] == T[n][1], P[n, m] == T[n][1]
            cells += [int((a & ~b).sum()), int((~a & b).sum())]
        rows.append(cells)
    L += table_md(["对照", "lt_j1 NOTE 对/对照错", "lt_j1 对照对/NOTE 错",
                   "lt_j2 NOTE 对/对照错", "lt_j2 对照对/NOTE 错"], rows)

    L += ["## 逐类 F1", ""]
    for n in C.TABLES:
        classes, y = T[n][0], T[n][1]
        L += [f"### {n}", ""]
        L += table_md(["类别", "条数"] + list(C.METHODS),
                      [[c, int((y == i).sum())] + [f"{S[n, m][2][i]:.3f}" for m in C.METHODS]
                       for i, c in enumerate(classes)])

    L += ["## 生成样例（lt_j1，固定取第 0、n/3、2n/3 行）", ""]
    texts = T["lt_j1"][3]
    idx = [0, len(texts) // 3, 2 * len(texts) // 3]
    for m in C.METHODS:
        L += [f"### {m}", ""]
        z = Z["lt_j1", m]
        for i in idx:
            if "generated" in z:
                extra = f"（donor 行 {int(z['donor'][i])}）" if "donor" in z else ""
                L.append(f"- `{texts[i]}` -> `{C.one_line(str(z['generated'][i]))}`{extra}")
            else:
                L.append(f"- `{texts[i]}` -> 不生成文字；预测 {T['lt_j1'][0][int(z['pred'][i])]}")
        L.append("")

    L += ["## 局限", "",
          "- 之前已看过 NOTE 和 ZERO 在 lt_j1、lt_j2 上的成绩，不是盲测；新对照在这两表上此前从未运行。",
          "- 一个模型、一个合成来源、每种对照一种措辞；结论不能推到真实数据。",
          "- 调用次数相同，但生成 token 数不同：REVIEW、REORDER 不生成文字。",
          "- SHAM 的排列用种子 4100 生成，违反约束的位置用同一生成器的随机交换修复。", ""]
    (OUT / "CONTROL.md").write_text("\n".join(L), encoding="utf8")

    with open(OUT / "summary.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["table", "method", "macro_f1", "accuracy", "empty_rate", "at_limit_rate",
                    "note_minus_method", "ci_lo", "ci_hi", "p", "holm_p"])
        for n in C.TABLES:
            for m in C.METHODS:
                r = gen_rate.get((n, m), ("", ""))
                d = "" if m == "NOTE" else S[n, "NOTE"][0] - S[n, m][0]
                w.writerow([n, m, S[n, m][0], S[n, m][1], r[0], r[1], d, "", "", "", ""])
        for m in C.METHODS:
            c = comp.get(m, {})
            w.writerow(["mean", m, mean_f1[m], mean_acc[m], "", ""] +
                       [c.get(k, "") for k in ("diff", "lo", "hi", "p", "holm")])
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
