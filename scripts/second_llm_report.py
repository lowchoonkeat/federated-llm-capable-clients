"""Metrics, the W1-W3 tests and decision rules of SECOND_LLM_PLAN.md. Reads results_second_llm
and (read only) results_partial / results_server_gen, writes SECOND_LLM.md and summary.csv in
results_second_llm. Usage: python scripts/second_llm_report.py
"""
import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import control_two_call_report as CR
import distill as X
import partial as P
import partial_report as PR
import second_llm as S
import server_gen as G
import server_gen_report as SR

M = P.MAIN_M
FED = f"FED-S@{M}"
# name, A, B, matching comparison of qwen3 in the earlier summary.csv
HYPOTHESES = (("W1", FED, f"LOCAL-S@{M}", "H1"), ("W2", FED, "EMB-ZS", "H2"),
              ("W3", FED, "SYN-CLS", "V1"))
TITLES = {"W1": "协作有价值", "W2": "好过不需训练、U 自己能运行的零样本分类",
          "W3": "联邦训练好过服务器生成数据"}
FOCUS = (FED, f"LOCAL-S@{M}", "EMB-ZS", "SYN-CLS", "FUSE")       # accuracy and coverage recall
DESCRIPTIVE = (
    ("FED-S@20", "EMB-ZS"), ("FED-S@20", "SYN-CLS"),
    ("FED-S@10", "LOCAL-S@10"), ("FED-S@10", "EMB-ZS"), ("FED-S@10", "SYN-CLS"),
    ("FED-S@2", "LOCAL-S@2"), ("FED-S@2", "EMB-ZS"), ("FED-S@2", "SYN-CLS"),
    (FED, f"ENS-S@{M}"), ("FUSE", "SYN-CLS"), ("FUSE", FED))
ALL_PASS = "三项都过：可说在合成数据上，这三项结论在两个不同厂商的大模型上都成立。"
FIXED = ("不论结果如何，都不重跑，不换模型、提示、种子、比例，不加模块。PARTIAL 与 V1 的原结论保留并一起写。",
         "方案写于看过 PARTIAL 与 V1 全部成绩之后，判定表已用过两次：这是稳健性检查，不是独立确认。")


def has_syn(method):
    return method.startswith("SYN") or method == "FUSE"


# ------------------------------------------------------------------ predictions
def fed_probs(name, m, r, rounds, n, K):
    return X.assemble([S.judge_path(name, "FED-S", m, f, r) for f in range(P.N_FOLDS)],
                      f"probs{rounds}", n, K)


def local_probs(name, m, r, rounds, n, K):
    """(m, n, K) as partial_report.local_probs, from the files of this run."""
    full, seen = np.full((m, n, K), np.nan), np.zeros(n, int)
    for f in range(P.N_FOLDS):
        z = np.load(S.judge_path(name, "LOCAL-S", max(P.LOCAL_MS), f, r))
        order = z["client"].tolist()
        rows = [order.index(k) for k in P.draw_s(name, f, r, m)]
        full[:, z["idx"]] = z[f"probs{rounds}"][rows]
        seen[z["idx"]] += 1
    assert (seen == 1).all() and np.isfinite(full).all()
    return full


def predictions(name, s):
    """method -> int array (reps, units, n); units = the m single models for LOCAL-S, else 1."""
    classes, y, _, _ = P.load_table(name)
    n, K = len(y), len(classes)
    reps, sel = P.REPS, s["partial_selected"]
    out, fed = {}, {}
    for m in P.FED_MS:
        fed[m] = np.stack([fed_probs(name, m, r, sel["FED-S"]["rounds"], n, K) for r in reps])
        out[f"FED-S@{m}"] = fed[m].argmax(-1)[:, None]
    for m in P.LOCAL_MS:
        probs = [local_probs(name, m, r, sel["LOCAL-S"]["rounds"], n, K) for r in reps]
        out[f"LOCAL-S@{m}"] = np.stack([p.argmax(-1) for p in probs])
        out[f"ENS-S@{m}"] = np.stack([p.mean(0).argmax(-1)[None] for p in probs])
    out["EMB-ZS"] = np.tile(np.load(S.emb_path(name))[S.EMB_VARIANT].argmax(1), (len(reps), 1, 1))
    syn = {}
    for prompt, v in s["per_prompt"].items():
        syn[prompt] = np.stack([np.load(S.syn_judge_path(name, prompt, r))[f"probs{v['rounds']}"]
                                for r in reps]).astype(np.float64)
        assert syn[prompt].shape == (len(reps), n, K)
        out[f"SYN-{prompt}"] = syn[prompt].argmax(-1)[:, None]
    if s["prompt"] is not None:
        out["SYN-CLS"] = out[f"SYN-{s['prompt']}"]
        out["FUSE"] = ((fed[M] + syn[s["prompt"]]) / 2).argmax(-1)[:, None]
    for method, key in (("LLM-COT", "COT128"), ("LLM-ZERO", "ZERO")):
        out[method] = np.tile(S.llm_labels(name, key), (len(reps), 1, 1))
    return out


# ------------------------------------------------------------------ tests and rules
def judge(compare, has_w3):
    """-> {W: result or None}. Holm over the three; an undeterminable W3 counts as p = 1."""
    H = {h: compare(a, b) if (h != "W3" or has_w3) else None for h, a, b, _ in HYPOTHESES}
    for h, v in zip(H, CR.holm([H[h]["p"] if H[h] else 1.0 for h in H])):
        if H[h]:
            c = H[h]
            c["holm"] = float(v)
            c["failed"] = PR.passes(c["diff"], c["lo"], c["holm"], c["per"], c["positive"])
    return H


def conclusions(H):
    out = []
    if all(c is not None and not c["failed"] for c in H.values()):
        out.append(ALL_PASS)
    for h, c in H.items():
        if c is None:
            out.append(f"{h}（{TITLES[h]}）无法判定：两版生成提示都有类别少于 {G.MIN_LINES} 条。")
            continue
        if not c["failed"]:
            out.append(f"{h}（{TITLES[h]}）过。")
            continue
        out.append(f"{h}（{TITLES[h]}）不过：该项结论须写为“依赖所用大模型”，并并列报告两个模型的数字。")
        if c["hi"] < 0:
            out.append(f"{h} 的 95% CI 上限 < 0：换模型后方向相反。")
    return out + list(FIXED)


# ------------------------------------------------------------------ qwen3 numbers (read only)
def qwen_summary():
    """-> methods: name -> (macro_f1, accuracy); tests: name -> summary row."""
    methods, tests = {}, {}
    for folder in (P.OUT, S.SERVER_GEN_OUT):
        with open(folder / "summary.csv", encoding="utf8") as fh:
            for row in csv.DictReader(fh):
                if row["kind"] == "method" and row["table"] == "mean":
                    methods.setdefault(row["name"], (float(row["macro_f1"]), float(row["accuracy"])))
                elif row["kind"] == "hypothesis":
                    tests[row["name"]] = row
    return methods, tests


def section(path, head):
    """The lines of one section of an earlier report, word for word."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf8").split("\n")
    start = next((i for i, s in enumerate(lines) if s.startswith(head)), None)
    if start is None:
        return []
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return [s for s in lines[start + 1:end] if s.strip()]


# ------------------------------------------------------------------ secondary
def coverage(name, preds, methods):
    """method -> (reps, 2) recall of covered / uncovered classes (m = 4)."""
    classes, y, _, groups = P.load_table(name)
    K = len(classes)
    folds = X.make_folds(y, groups, P.FOLD_SEEDS[name])
    cov = {m: np.full((len(P.REPS), 2), np.nan) for m in methods}
    for i, r in enumerate(P.REPS):
        covered = np.zeros(len(y), bool)
        for f in range(P.N_FOLDS):
            tr, te, parts, _ = P.split_of(y, groups, folds, f, r)
            covered[te] = PR.covered_classes(y[tr], parts, P.draw_s(name, f, r, M), K)[y[te]]
        for m in methods:
            cov[m][i] = PR.recall_on(y, preds[m][i], covered), PR.recall_on(y, preds[m][i], ~covered)
    return cov


def pseudo_labels(name):
    """accuracy of COT128 of qwen3 and of Phi-4-mini, and their agreement (scored here only)."""
    y = P.load_table(name)[1]
    old, new = P.labels_of(name, "COT128"), S.llm_labels(name, "COT128")
    return float((old == y).mean()), float((new == y).mean()), float((old == new).mean())


# ------------------------------------------------------------------ report
def main():
    with S.redirected():
        s = S.verify_frozen()
    info = {n: P.load_table(n) for n in P.JUDGE}
    classes = info[P.JUDGE[0]][0]
    assert all(info[n][0] == classes for n in P.JUDGE)
    K = len(classes)
    tables = [(info[n][1], info[n][3]) for n in P.JUDGE]
    preds = [predictions(n, s) for n in P.JUDGE]
    methods = list(preds[0])
    f1, acc = {}, {}
    for t, (y, _) in enumerate(tables):
        for m in methods:
            f1[t, m] = PR.f1_per_rep(y, preds[t][m], K)
            acc[t, m] = (preds[t][m] == y).mean(axis=(1, 2))
    mean_f1 = {m: float((f1[0, m].mean() + f1[1, m].mean()) / 2) for m in methods}
    mean_acc = {m: float((acc[0, m].mean() + acc[1, m].mean()) / 2) for m in methods}

    has_w3 = s["prompt"] is not None
    compare = PR.Comparer(tables, preds, K)
    H = judge(compare, has_w3)
    other = {f"{a} − {b}": compare(a, b, test=False) for a, b in DESCRIPTIVE
             if has_w3 or not (has_syn(a) or has_syn(b))}
    md, ci = PR.md, PR.ci
    n_units = len(P.REPS) * len(P.JUDGE)
    old_methods, old_tests = qwen_summary()

    L = ["# 换第二个大模型（Phi-4-mini）重做：结果", "",
         f"按 SECOND_LLM_PLAN.md（冻结方案）。只用合成数据；大模型 {S.MODEL_NAME}（版本 "
         f"`{S.REVISION}`，{s['model']['dtype']}）。selected.json 冻结于 {s['frozen_at']}。", "",
         "## 结论（按事先定下的规则）", ""]
    L += ["- " + c for c in conclusions(H)] + [""]
    for title, path in (("PARTIAL（qwen3）的原结论", P.OUT / "PARTIAL.md"),
                        ("V1（qwen3）的原结论", S.SERVER_GEN_OUT / "SERVER_GEN.md")):
        old = section(path, "## 结论")
        if old:
            L += [title + "：", ""] + old + [""]

    syn_name = f"SYN-CLS = SYN-{s['prompt']}（开发集选中）。" if has_w3 else "SYN-CLS 无法判定。"
    L += [f"## 判定（m={M}）", "",
          f"差 = A − B，Macro-F1（{K} 类），两表平均。95% CI 与 p：按商户组，{PR.N_RESAMPLE} 次（种子 "
          f"{PR.BOOT_SEED} / {PR.PERM_SEED}）。敏感性 CI 另对重复有放回重抽样。W1–W3 一起做 Holm。"
          + syn_name, ""]
    rows = []
    for h, a, b, _ in HYPOTHESES:
        c = H[h]
        if c is None:
            rows.append([f"{h} {TITLES[h]}", f"{a} − {b}"] + ["-"] * 8 + ["无法判定"])
            continue
        rows.append([f"{h} {TITLES[h]}", f"{a} − {b}", f"{c['diff']:+.4f}", ci(c),
                     ci(c, "slo", "shi"), f"{c['p']:.4f}", f"{c['holm']:.4f}",
                     f"{c['per'][0]:+.4f}", f"{c['per'][1]:+.4f}", c["positive"],
                     "过" if not c["failed"] else "不过（" + "、".join(c["failed"]) + "）"])
    L += md(["假设", "A − B", "差", "95% CI", "敏感性 CI", "p", "Holm p", "lt_p1 差", "lt_p2 差",
             f"表×重复差>0（共 {n_units}）", "判定"], rows)
    L += md(["假设", "lt_p1 各重复的差", "lt_p2 各重复的差"],
            [[h] + [" / ".join(f"{v:+.4f}" for v in c["rep_table"][t]) for t in (0, 1)]
             for h, c in H.items() if c])

    L += ["## 两个大模型并列", "", "qwen3 的数字读自 results_partial/summary.csv 与 "
          "results_server_gen/summary.csv。V1 只有一项检验，其 p 未做 Holm。", ""]
    rows = []
    for h, a, b, old in HYPOTHESES:
        o, c = old_tests[old], H[h]
        rows.append([f"{h} / {old}", f"{a} − {b}", f"{float(o['diff']):+.4f}",
                     f"[{float(o['ci_lo']):+.4f}, {float(o['ci_hi']):+.4f}]",
                     "过" if o["passed"] == "True" else "不过",
                     f"{c['diff']:+.4f}" if c else "-", ci(c) if c else "-",
                     ("过" if not c["failed"] else "不过") if c else "无法判定"])
    L += md(["项", "A − B", "qwen3 差", "qwen3 95% CI", "qwen3 判定", "Phi-4-mini 差",
             "Phi-4-mini 95% CI", "Phi-4-mini 判定"], rows)
    rows = []
    for m in methods:
        o = old_methods.get(m)
        rows.append([m, f"{o[0]:.4f}" if o else "-", f"{mean_f1[m]:.4f}",
                     f"{o[1]:.4f}" if o else "-", f"{mean_acc[m]:.4f}"])
    L += ["SYN-G1、SYN-G2、SYN-CLS 两个模型各用自己开发集选中的提示与设置。", ""]
    L += md(["方法", "Macro-F1 qwen3", "Macro-F1 Phi-4-mini", "Acc qwen3", "Acc Phi-4-mini"], rows)

    L += ["## 描述性比较（不做检验，不能替代判定）", ""]
    L += md(["A − B", "差", "95% CI", "敏感性 CI", "lt_p1 差", "lt_p2 差", f"正的个数（共 {n_units}）"],
            [[name, f"{c['diff']:+.4f}", ci(c), ci(c, "slo", "shi"), f"{c['per'][0]:+.4f}",
              f"{c['per'][1]:+.4f}", c["positive"]] for name, c in other.items()])
    L += [f"FUSE = {FED} 与 SYN-CLS 概率的算术平均（同一重复）。", ""]

    L += ["## 各方法", "", "各重复平均；LOCAL-S 为 m 个单独模型各自指标的平均。", ""]
    L += md(["方法", "Macro-F1 lt_p1", "Macro-F1 lt_p2", "Macro-F1 平均", "Acc lt_p1", "Acc lt_p2",
             "Acc 平均"],
            [[m] + [f"{f1[t, m].mean():.4f}" for t in (0, 1)] + [f"{mean_f1[m]:.4f}"]
             + [f"{acc[t, m].mean():.4f}" for t in (0, 1)] + [f"{mean_acc[m]:.4f}"] for m in methods])

    focus = [m for m in FOCUS if m in preds[0]]
    cov = [coverage(n, preds[t], focus) for t, n in enumerate(P.JUDGE)]
    L += [f"## 覆盖（m={M}）", "",
          "已覆盖 = 该折 S 的训练数据含该类（真实标签）。合并召回率，先按表、重复计算再平均。", ""]
    L += md(["方法", "Accuracy", "已覆盖类召回率", "未覆盖类召回率"],
            [[m, f"{mean_acc[m]:.4f}"]
             + [SR.nanmean(v) for v in np.concatenate([cov[t][m] for t in range(2)]).T]
             for m in focus])

    L += ["## 伪标签（COT128，事后评分）", ""]
    L += md(["表", "qwen3 准确率", "Phi-4-mini 准确率", "两者一致率"],
            [[n] + [f"{v:.4f}" for v in pseudo_labels(n)] for n in P.JUDGE])

    fmt = G.read_json(S.format_path())
    L += ["## 格式检查", "",
          f"lt_dev 前 {fmt['rows']} 行，ZERO 提示下全词表最大概率 token 属于类别字母：{fmt['letters']}/"
          f"{fmt['rows']}（{fmt['share']:.4f}）。只报告，不作门槛。", ""]

    all_classes = P.load_table(P.DEV)[0]
    counts = {(p, r): G.read_json(S.counts_path(p, r)) for p in G.PROMPTS for r in G.REPS}
    raws = [G.read_json(p) for p in sorted((S.OUT / "llm").glob("raw_*.json"))]
    outputs = [o for raw in raws for o in raw["outputs"]]
    examples = G.read_json(S.examples_path())
    ex_raw = G.read_json(S.examples_raw_path())["outputs"]
    L += ["## 生成数据", "",
          f"每格依次为重复 {' / '.join(map(str, G.REPS))}。去重前 = 清理后的行数；去重后 = 按小写去重；"
          f"最终 = 前 {G.KEEP} 条。判定只用其中 {K} 类。"
          f"SYN 生成 {len(outputs)} 次单类别调用，{sum(not o['ended'] for o in outputs)} 次未以结束符收尾。", ""]
    L += md(["类别", "提示", "去重前", "去重后", "最终"],
            [[c, p] + [" / ".join(str(counts[p, r][c][k]) for r in G.REPS)
                       for k in ("before", "unique", "kept")]
             for c in all_classes for p in G.PROMPTS])
    raw_lines = {}
    for raw in raws:
        for o in raw["outputs"]:
            key = o["class"], raw["prompt"], raw["rep"]
            raw_lines[key] = raw_lines.get(key, 0) + len(o["text"].split("\n"))
    L += ["清理前（模型原始输出）的行数：", ""]
    L += md(["类别", "提示", "原始行数"],
            [[c, p, " / ".join(str(raw_lines[c, p, r]) for r in G.REPS)]
             for c in all_classes for p in G.PROMPTS])
    for p, reps in s["failed"].items():
        L += [f"提示 {p} 失败（不参加选择）：" + "；".join(
            f"重复 {r}: " + "，".join(f"{c} {n}" for c, n in v.items()) for r, v in reps.items()), ""]
    L += [f"EMB-ZS (c) 示例：{sum(o['ended'] for o in ex_raw)}/{len(ex_raw)} 次以结束符收尾。", ""]
    L += md(["类别", "清理前行数", "清理后行数"],
            [[o["class"], len(o["text"].split("\n")), len(examples[o["class"]])] for o in ex_raw])

    L += ["## 开发集上的选择（lt_dev 全表，16 类，5 个重复平均 Macro-F1）", "",
          "FED-S、LOCAL-S 不重选设置，沿用 PARTIAL："
          + "；".join(f"{m} lr {v['lr']:g}、{v['rounds']} 轮" for m, v in s["partial_selected"].items())
          + "。", ""]
    if has_w3:
        L += md(["提示", "lr", "轮数", "Macro-F1", "lr 在网格边缘", "轮数在网格边缘", "选中"],
                [[p, f"{v['lr']:g}", v["rounds"], f"{v['f1']:.4f}", "是" if v["lr_edge"] else "否",
                  "是" if v["rounds_edge"] else "否", "SYN-CLS" if p == s["prompt"] else ""]
                 for p, v in s["per_prompt"].items()])
        best = s["per_prompt"][s["prompt"]]
        if best["lr_edge"] or best["rounds_edge"]:
            L += ["SYN-CLS 选中的设置仍在网格边缘；按方案不再扩大。", ""]
        L += [f"网格（{len(s['dev_scores'])} 组）：", ""]
        L += md(["提示", "lr", "轮数", "Macro-F1"],
                [[x["prompt"], f"{x['lr']:g}", x["rounds"], f"{x['f1']:.4f}"]
                 for x in s["dev_scores"]])
    else:
        L += ["两版提示都失败，没有 SYN 网格。", ""]

    L += ["## 局限", "",
          "- 同一合成来源、判定表已用过；两个大模型都是约 4B 级。",
          "- FED-S 的设置按 qwen3 的伪标签选出。",
          "- COT128 提示是在 lt_j1/lt_j2 上看到 qwen3 的好成绩后选用的，对新模型未必合适。",
          "- 结论不能推到真实数据。", ""]
    (S.OUT / "SECOND_LLM.md").write_text("\n".join(L), encoding="utf8")

    with open(S.OUT / "summary.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "table", "name", "macro_f1", "accuracy", "diff", "ci_lo", "ci_hi",
                    "sens_lo", "sens_hi", "p", "holm_p", "positive", "passed"])
        for t, n in enumerate(P.JUDGE):
            for m in methods:
                for i, r in enumerate(P.REPS):
                    w.writerow([f"method_rep{r}", n, m, f1[t, m][i], acc[t, m][i]] + [""] * 9)
        for m in methods:
            w.writerow(["method", "mean", m, mean_f1[m], mean_acc[m]] + [""] * 9)
        for h, c in H.items():
            if c is None:
                w.writerow(["hypothesis", "mean", h] + [""] * 10 + ["undetermined"])
                continue
            w.writerow(["hypothesis", "mean", h, "", "", c["diff"], c["lo"], c["hi"], c["slo"],
                        c["shi"], c["p"], c["holm"], c["positive"], not c["failed"]])
        for name, c in other.items():
            w.writerow(["comparison", "mean", name.replace("−", "-"), "", "", c["diff"], c["lo"],
                        c["hi"], c["slo"], c["shi"], "", "", c["positive"], ""])
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
