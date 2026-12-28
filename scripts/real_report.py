"""Metrics and report of REAL_DATA_PLAN.md. The only script that reads the labels (for scoring).
Reads results_real/private, writes results_real/REAL.md and summary.csv with aggregates only.
Usage: python scripts/real_report.py
"""
import csv
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import real_eval as E

LABELS = "stage_b_owner_notes_with_confirmed_labels.csv"
PRIMARY = ("Bills & Utilities", "Entertainment", "Food & Dining", "Health & Medical",
           "Personal Care", "Shopping", "Transfers", "Transportation")
MAJ_CLASS = "Food & Dining"
MIN_PRIMARY = 5
N_BOOT, BOOT_SEED = 10000, 7900
METHODS = ("FED-S", "LOCAL-S", "EMB-ZS", "SYN-CLS", "FUSE", "MAJ", "LLM-COT", "LLM-ZERO")
PAIRS = (("FED-S", "LOCAL-S"), ("FED-S", "EMB-ZS"), ("FED-S", "SYN-CLS"), ("FED-S", "MAJ"))
VARIANTS = (("all", "全部 U 交易"), ("dedup", "去掉与 S 重复描述的 U 交易"))
CONSISTENT = "方向与合成数据一致"
UNDECIDED = "真实数据不足以判断"
OPPOSITE = "在这批真实数据上方向相反"


# ------------------------------------------------------------------ inputs
def load_labels(records, classes):
    """Class index of every row, matched by record. Only these two columns are read."""
    t = pd.read_csv(E.DATA_DIR / LABELS, usecols=["record_id", "reference_label"],
                    encoding="utf-8-sig")
    of = dict(zip(t["record_id"].astype(str), t["reference_label"].astype(str).str.strip()))
    if len(of) != len(t) or set(of) != set(records):
        raise E.SafeError("the label file does not match the transaction records one to one")
    number = {c: i for i, c in enumerate(classes)}
    if any(of[r] not in number for r in records):
        raise E.SafeError("a label is not one of the category names")
    return np.asarray([number[of[r]] for r in records], np.int64)


def complete(key):
    """Are all predictions of one model present?"""
    paths = [E.labels_path(key, m) for m in E.LABEL_METHODS] + [E.emb_zs_path(key),
                                                                E.counts_path(key)]
    paths += [E.syn_pred_path(key, r) for r in E.SYN_REPS]
    paths += [E.draw_path(key, m, d) for m in ("FED-S", "LOCAL-S") for d in range(E.N_DRAWS)]
    return all(p.exists() for p in paths)


def load_predictions(key, classes, person):
    """method -> per draw, an int array (models, rows of U); 6 models for LOCAL-S, else 1."""
    def labels(method):
        return np.load(E.labels_path(key, method))["probs"].argmax(1)

    cot, zero = labels("COT128"), labels("ZERO")
    emb = np.load(E.emb_zs_path(key))["sims"].argmax(1)
    syn = [np.load(E.syn_pred_path(key, r))["probs"] for r in E.SYN_REPS]
    maj = np.full(len(person), classes.index(MAJ_CLASS))
    out = {m: [] for m in METHODS}
    for d in range(E.N_DRAWS):
        u = E.u_rows(person, d)
        probs = {}
        for method in ("FED-S", "LOCAL-S"):
            z = np.load(E.draw_path(key, method, d))
            if not (np.array_equal(z["idx"], u) and np.array_equal(z["client"], E.draw_s(d))):
                raise E.SafeError(f"{key} {method} draw {d}: rows or clients do not match")
            probs[method] = z["probs"].astype(np.float64)
        s = syn[d % len(E.SYN_REPS)][u].astype(np.float64)
        out["FED-S"].append(probs["FED-S"].argmax(1)[None])
        out["LOCAL-S"].append(probs["LOCAL-S"].argmax(2))
        out["SYN-CLS"].append(s.argmax(1)[None])
        out["FUSE"].append(((probs["FED-S"] + s) / 2).argmax(1)[None])
        out["EMB-ZS"].append(emb[u][None])
        out["MAJ"].append(maj[u][None])
        out["LLM-COT"].append(cot[u][None])
        out["LLM-ZERO"].append(zero[u][None])
    return out


# ------------------------------------------------------------------ metrics
def resample_weights(n_people, n=N_BOOT, seed=BOOT_SEED):
    """(n, people): how often each participant is drawn, with replacement."""
    idx = np.random.default_rng(seed).integers(0, n_people, size=(n, n_people))
    flat = (idx + n_people * np.arange(n)[:, None]).ravel()
    return np.bincount(flat, minlength=n * n_people).reshape(n, n_people).astype(np.float64)


def counts(y, pred, person, n_people, classes):
    """y, person: rows of one draw; pred: (models, rows). -> tp, fp, fn (models, people, K) over
    the classes given (a false positive may come from a row of any true class), and correct
    (models, people), total (people,)."""
    pred = np.atleast_2d(pred)
    M, K = len(pred), len(classes)
    tp, fp, fn = (np.zeros((M, n_people, K)) for _ in range(3))
    correct = np.zeros((M, n_people))
    total = np.bincount(person, minlength=n_people).astype(np.float64)
    for m in range(M):
        correct[m] = np.bincount(person, weights=(pred[m] == y).astype(float), minlength=n_people)
        for k, c in enumerate(classes):
            is_y, is_p = y == c, pred[m] == c
            for store, rows in ((tp, is_y & is_p), (fp, ~is_y & is_p), (fn, is_y & ~is_p)):
                store[m, :, k] = np.bincount(person[rows], minlength=n_people)
    return tp, fp, fn, correct, total


def weighted_metrics(tp, fp, fn, correct, total, W):
    """Macro-F1 and accuracy of one draw under every weight vector W (B, people). A class with
    no weighted true sample is left out; several models are averaged. -> (B,), (B,)."""
    TP, FP, FN = (np.einsum("bp,mpk->bmk", W, a, optimize=True) for a in (tp, fp, fn))
    present = (TP + FN) > 0
    f1 = np.divide(2 * TP, 2 * TP + FP + FN, out=np.zeros_like(TP), where=present)
    n = present.sum(2)
    macro = np.divide(f1.sum(2), n, out=np.full(n.shape, np.nan), where=n > 0)
    size = (W @ total)[:, None]
    hit = W @ correct.T
    acc = np.divide(hit, size, out=np.full(hit.shape, np.nan), where=size > 0)
    return macro.mean(1), acc.mean(1)


def mean_over_draws(values):
    """(draws, B) -> (B,), draws without a defined value left out."""
    ok = np.isfinite(values)
    n = ok.sum(0)
    return np.divide(np.where(ok, values, 0).sum(0), n, out=np.full(n.shape, np.nan), where=n > 0)


def score(y, person, n_people, rows, preds, primary, W):
    """rows: per draw the scored row numbers; preds: per draw (models, rows).
    -> dict(f1=(draws, B), acc=(draws, B))."""
    f1, acc = [], []
    for u, pred in zip(rows, preds):
        a, b = weighted_metrics(*counts(y[u], pred, person[u], n_people, primary), W)
        f1.append(a)
        acc.append(b)
    return dict(f1=np.asarray(f1), acc=np.asarray(acc))


def recalls(y, rows, preds, n_classes):
    """Recall of every class: mean over models, then over the draws whose U holds the class."""
    total, n = np.zeros(n_classes), np.zeros(n_classes)
    for u, pred in zip(rows, preds):
        for c in range(n_classes):
            here = y[u] == c
            if here.any():
                total[c] += (np.atleast_2d(pred)[:, here] == c).mean()
                n[c] += 1
    return np.divide(total, n, out=np.full(n_classes, np.nan), where=n > 0)


def evaluate(y, person, n_people, rows, preds, primary, n_classes, W):
    """preds: method -> per draw predictions. Point values and resampled values per method."""
    ones = np.ones((1, n_people))
    out = {}
    for method, p in preds.items():
        point = score(y, person, n_people, rows, p, primary, ones)
        boot = score(y, person, n_people, rows, p, primary, W)
        out[method] = dict(
            f1=float(mean_over_draws(point["f1"])[0]), acc=float(mean_over_draws(point["acc"])[0]),
            f1_draws=point["f1"][:, 0], f1_boot=mean_over_draws(boot["f1"]),
            acc_boot=mean_over_draws(boot["acc"]), recall=recalls(y, rows, p, n_classes))
    return out


def difference(res, a, b):
    d = res[a]["f1_boot"] - res[b]["f1_boot"]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    per_draw = res[a]["f1_draws"] - res[b]["f1_draws"]
    return dict(a=a, b=b, diff=res[a]["f1"] - res[b]["f1"], lo=float(lo), hi=float(hi),
                positive=int((per_draw > 1e-12).sum()), draws=len(per_draw),
                acc_diff=res[a]["acc"] - res[b]["acc"])


def verdict(lo, hi):
    if lo > 0:
        return CONSISTENT
    if hi < 0:
        return OPPOSITE
    return UNDECIDED


def dedup_rows(desc, person, d):
    """U rows of draw d whose lower-case description does not occur in S of that draw."""
    in_s = np.isin(person, E.draw_s(d))
    seen = {str(s).lower() for s in desc[in_s]}
    u = E.u_rows(person, d)
    return u[[str(desc[i]).lower() not in seen for i in u]]


def analyse(key, classes, data, y, W):
    person, n_people = data["person"], E.N_PEOPLE
    preds = load_predictions(key, list(classes), person)
    primary = [classes.index(c) for c in PRIMARY]
    u = [E.u_rows(person, d) for d in range(E.N_DRAWS)]
    out = {}
    for variant, _ in VARIANTS:
        rows, p = u, preds
        if variant == "dedup":
            rows = [dedup_rows(data["desc"], person, d) for d in range(E.N_DRAWS)]
            p = {m: [x[:, np.isin(a, b)] for x, a, b in zip(v, u, rows)] for m, v in preds.items()}
        res = evaluate(y, person, n_people, rows, p, primary, len(classes), W)
        out[variant] = dict(methods=res, diffs=[difference(res, a, b) for a, b in PAIRS],
                            rows=float(np.mean([len(r) for r in rows])))
    return out


# ------------------------------------------------------------------ report
def num(x):
    return "-" if not np.isfinite(x) else f"{x:.3f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def diff_rows(diffs, sentences):
    rows = []
    for x in diffs:
        row = [f"{x['a']} − {x['b']}", f"{x['diff']:+.3f}", f"[{x['lo']:+.3f}, {x['hi']:+.3f}]",
               f"{x['positive']}/{x['draws']}", f"{x['acc_diff']:+.3f}"]
        rows.append(row + ([verdict(x["lo"], x["hi"])] if sentences else []))
    return rows


def generation_lines(key):
    counts_ = E.read_json(E.counts_path(key))
    examples = E.read_json(E.examples_path(key))
    lines = [f"- {key}：EMB-ZS 示例共 {sum(map(len, examples.values()))} 条（每类 "
             f"{min(map(len, examples.values()))}–{max(map(len, examples.values()))} 条）。"]
    for prompt, reps in counts_.items():
        for r, per_class in sorted(reps.items()):
            kept = {c: v["kept"] for c, v in per_class.items()}
            short = {c: n for c, n in kept.items() if n < E.G.MIN_LINES}
            lines.append(f"- {key}：SYN {prompt} 第 {r} 组 {sum(kept.values())} 条（每类 "
                         f"{min(kept.values())}–{max(kept.values())} 条）"
                         + (f"；少于 {E.G.MIN_LINES} 条的类（用现有条数）：{short}" if short else "")
                         + "。")
    return lines


def build(results, classes, y, data, extra_keys):
    person = data["person"]
    main = results["qwen3"]
    in_s = [np.isin(person, E.draw_s(d)) for d in range(E.N_DRAWS)]
    s_classes = float(np.mean([len(np.unique(y[m])) for m in in_s]))
    per_class = np.bincount(y, minlength=len(classes))
    many = {classes[c] for c in np.flatnonzero(per_class >= MIN_PRIMARY)}

    md = ["# 真实参与者数据评估（REAL_DATA_PLAN.md，V3）", "",
          f"{E.N_ROWS} 笔交易，{E.N_PEOPLE} 位参与者，{len(classes)} 个类别名，其中 "
          f"{int((per_class > 0).sum())} 类有数据。{E.N_DRAWS} 次抽取，每次 {E.N_S} 位参与者为 S，"
          f"其余为 U，只在 U 上评分。每次 S 中出现的真实类别数平均 {s_classes:.2f}。", "",
          "数据使用状态：导师批准、30 位参与者都有同意记录、**没有机构伦理委员会的批准或豁免文件**。", ""]
    if many != set(PRIMARY):
        md += [f"注意：至少 {MIN_PRIMARY} 笔的类别与方案列出的 8 类不一致；主要指标仍按方案的 8 类。", ""]

    md += ["## 主要结果（qwen3，8 类 Macro-F1 之差）", "",
           f"95% CI：按参与者有放回重抽样 {N_BOOT} 次（种子 {BOOT_SEED}），以已训练的模型为条件。"
           "“差>0”只作计数（各次抽取共用同一批人，不做检验）。", ""]
    md += table(["比较", "Macro-F1 差", "95% CI", "差>0 次数", "Accuracy 差", "按规则的句子"],
                diff_rows(main["all"]["diffs"], True))
    md += [""]
    for x in main["all"]["diffs"]:
        sentence = verdict(x["lo"], x["hi"])
        md.append(f"- {x['a']} − {x['b']}：{sentence}。"
                  + ("（按方案须写入摘要。）" if sentence == OPPOSITE else ""))
    md += [""]

    keys = ["qwen3"] + extra_keys
    for variant, title in VARIANTS:
        md += [f"## 各方法（{title}；平均每次 {main[variant]['rows']:.1f} 笔）", ""]
        header = ["方法"] + [f"{k} {m}" for k in keys for m in ("Macro-F1（8 类）", "Accuracy")]
        md += table(header, [[m] + [num(results[k][variant]["methods"][m][f]) for k in keys
                                    for f in ("f1", "acc")] for m in METHODS])
        md += [""]
        if variant != "all":
            md += table(["比较（qwen3）", "Macro-F1 差", "95% CI", "差>0 次数", "Accuracy 差"],
                        diff_rows(main[variant]["diffs"], False)) + [""]
        for k in extra_keys:
            md += [f"第二个大模型 {k}（只作描述）：", ""]
            md += table(["比较", "Macro-F1 差", "95% CI", "差>0 次数", "Accuracy 差"],
                        diff_rows(results[k][variant]["diffs"], False)) + [""]

    for k in keys:
        md += [f"## 每类召回率（{k}，全部 U 交易，各次抽取平均）", ""]
        md += table(["类别"] + list(METHODS),
                    [[classes[c]] + [num(results[k]["all"]["methods"][m]["recall"][c])
                                     for m in METHODS]
                     for c in range(len(classes)) if per_class[c] > 0])
        md += [""]

    md += ["## 生成条数", ""]
    for k in keys:
        md += generation_lines(k)
    md += ["", "## 说明与局限", "",
           "- 样本很小且高度不均衡；便利样本，来源地与招募渠道有限。",
           "- 没有机构伦理委员会的批准或豁免文件。",
           "- 5 笔金额全空的交易按偏差记录 1 标为 [debit]。",
           "- 大模型可能认识部分商户；每人笔数约 8 笔，每个客户端的训练数据远少于合成实验。",
           "- FUSE、LLM-COT、LLM-ZERO 与第二个大模型只作描述。",
           "- 只评估一次，设置沿用合成开发集上选出的，未在本数据上调整。"]
    if "phi4mini" not in extra_keys:
        md.append("- 第二个大模型的结果不存在或不完整，本报告略去。")
    return "\n".join(md) + "\n"


def summary_rows(results, classes):
    rows = []
    for key, res in results.items():
        for variant, r in res.items():
            for m, v in r["methods"].items():
                rows.append(dict(llm=key, variant=variant, item=m, metric="macro_f1_8",
                                 value=v["f1"]))
                rows.append(dict(llm=key, variant=variant, item=m, metric="accuracy",
                                 value=v["acc"]))
                rows += [dict(llm=key, variant=variant, item=m, metric=f"recall:{c}",
                              value=v["recall"][i]) for i, c in enumerate(classes)
                         if np.isfinite(v["recall"][i])]
            for x in r["diffs"]:
                rows.append(dict(llm=key, variant=variant, item=f"{x['a']} - {x['b']}",
                                 metric="macro_f1_8_diff", value=x["diff"], ci_lo=x["lo"],
                                 ci_hi=x["hi"], draws_positive=x["positive"]))
    return rows


def report(n_boot=N_BOOT):
    E.verify_frozen("qwen3")
    if not complete("qwen3"):
        raise E.SafeError("predictions of qwen3 are not complete; run real_eval.py first")
    extra = []
    for key in E.LLM_KEYS[1:]:
        if complete(key):
            E.verify_frozen(key)
            extra.append(key)
    classes, data = list(E.load_classes()), E.load_data()
    y = load_labels(data["record"], classes)
    W = resample_weights(E.N_PEOPLE, n_boot)
    results = {k: analyse(k, classes, data, y, W) for k in ["qwen3"] + extra}
    (E.OUT / "REAL.md").write_text(build(results, classes, y, data, extra), encoding="utf8")
    with open(E.OUT / "summary.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, ["llm", "variant", "item", "metric", "value", "ci_lo", "ci_hi",
                               "draws_positive"])
        w.writeheader()
        w.writerows(summary_rows(results, classes))
    E.log(f"report written: REAL.md, summary.csv (models: {['qwen3'] + extra})")
    return results


def main():
    E.guarded_main(report)


if __name__ == "__main__":
    main()
