"""Metrics, the V1 test and the decision rule of SERVER_GEN_PLAN.md. Reads results_server_gen
and (read only) results_partial, writes SERVER_GEN.md and summary.csv.
Usage: python scripts/server_gen_report.py
"""
import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import distill as X
import partial as P
import partial_report as PR
import server_gen as G

M = P.MAIN_M
FED = f"FED-S@{M}"
A, B = FED, "SYN-CLS"
TITLE = "20% 客户端有大模型时，联邦训练好过服务器生成数据"
PARTIAL_METHODS = (FED, "FED-S@20", "FED-S@10", "FED-S@2", f"LOCAL-S@{M}", f"ENS-S@{M}", "EMB-ZS",
                   "LLM-COT", "LLM-ZERO", "CEN-S", "SUP-S")
SHOWN = (FED, "SYN-CLS", "SYN-G1", "SYN-G2", "FUSE", "FED-S@20", "FED-S@10", "FED-S@2",
         f"LOCAL-S@{M}", f"ENS-S@{M}", "EMB-ZS", "LLM-COT", "LLM-ZERO", "CEN-S", "SUP-S")
DESCRIPTIVE = (("FUSE", "SYN-CLS"), ("FUSE", FED), ("SYN-CLS", "EMB-ZS"),
               ("SYN-CLS", f"LOCAL-S@{M}"), ("FED-S@20", "SYN-CLS"), ("FED-S@10", "SYN-CLS"),
               ("FED-S@2", "SYN-CLS"))
FOCUS = (FED, "SYN-CLS", "FUSE")        # coverage recall and the U-client view
RULES = {
    "pass": "V1 过：可说在合成数据上，20% 客户端有大模型时，联邦训练也好过服务器生成数据的做法。",
    "server": "V1 不过，且 95% CI 上限 < 0：服务器生成数据更好，在此设定下联邦训练没有必要。",
    "none": "V1 不过：没有证据显示联邦训练优于服务器生成数据，不得说联邦训练必要。",
}
FIXED = ("不论哪种结果，都不重跑、不换提示/种子/比例、不加模块；PARTIAL 的 H1–H3 结论原文保留，"
         "并与本结果一起写。")


# ------------------------------------------------------------------ predictions
def partial_frozen():
    return P.verify_frozen()


def partial_predictions(name, ps):
    return PR.predictions(name, ps)


def fed_probs(name, ps, r, n, K):
    """(n, K): stored FED-S@4 out-of-fold probabilities of one repetition."""
    return X.assemble([P.judge_path(name, "FED-S", M, f, r) for f in range(P.N_FOLDS)],
                      f"probs{ps['selected']['FED-S']['rounds']}", n, K)


def predictions(name, ps, s):
    """method -> int array (reps, units, n), as in partial_report."""
    classes, y, _, _ = P.load_table(name)
    n, K = len(y), len(classes)
    old = partial_predictions(name, ps)
    out = {m: old[m] for m in PARTIAL_METHODS}
    syn = {}
    for prompt in G.PROMPTS:
        rounds = s["per_prompt"][prompt]["rounds"]
        syn[prompt] = np.stack([np.load(G.judge_path(name, prompt, r))[f"probs{rounds}"]
                                for r in G.REPS]).astype(np.float64)
        assert syn[prompt].shape == (len(G.REPS), n, K)
        out[f"SYN-{prompt}"] = syn[prompt].argmax(-1)[:, None]
    fed = np.stack([fed_probs(name, ps, r, n, K) for r in G.REPS])
    assert np.array_equal(fed.argmax(-1)[:, None], out[FED]), "stored FED-S predictions differ"
    out["SYN-CLS"] = out[f"SYN-{s['prompt']}"]
    out["FUSE"] = ((fed + syn[s["prompt"]]) / 2).argmax(-1)[:, None]
    return out


# ------------------------------------------------------------------ rule and secondary
def verdict(c):
    """c: diff, lo, hi, p, per, positive -> (failed conditions, 'pass' | 'server' | 'none').
    One test only, so p takes the place of the Holm p."""
    failed = [f.replace("Holm p", "p") for f in
              PR.passes(c["diff"], c["lo"], c["p"], c["per"], c["positive"])]
    return failed, "pass" if not failed else "server" if c["hi"] < 0 else "none"


def secondary(name, preds):
    """Coverage and U-client view as in partial_report.secondary, for the methods in FOCUS."""
    classes, y, _, groups = P.load_table(name)
    K = len(classes)
    folds = X.make_folds(y, groups, P.FOLD_SEEDS[name])
    cov = {m: np.full((len(G.REPS), 2), np.nan) for m in FOCUS}
    user = {m: [] for m in FOCUS}
    for i, r in enumerate(G.REPS):
        covered_row = np.zeros(len(y), bool)
        for f in range(P.N_FOLDS):
            tr, te, parts, _ = P.split_of(y, groups, folds, f, r)
            S = P.draw_s(name, f, r, M)
            covered_row[te] = PR.covered_classes(y[tr], parts, S, K)[y[te]]
            for k in sorted(set(range(P.N_CLIENTS)) - set(S.tolist())):
                for m in FOCUS:
                    user[m].append(PR.user_values(y[te], preds[m][i][:, te], y[tr][parts[k]], K))
        for m in FOCUS:
            cov[m][i] = (PR.recall_on(y, preds[m][i], covered_row),
                         PR.recall_on(y, preds[m][i], ~covered_row))
    return cov, user


def nanmean(v):
    v = np.asarray(v, float)
    return f"{v[~np.isnan(v)].mean():.4f}" if (~np.isnan(v)).any() else "-"


def generation_stats(classes):
    """Counts per class and prompt, exact lower-case matches with the judging tables, calls."""
    counts = {(p, r): G.read_json(G.counts_path(p, r)) for p in G.PROMPTS for r in G.REPS}
    data = {(p, r): G.read_json(G.syn_path(p, r)) for p in G.PROMPTS for r in G.REPS}
    real = {n: {str(t).lower() for t in P.load_table(n)[2]} for n in P.JUDGE}
    match = {(p, r, n): sum(s.lower() in real[n] for v in data[p, r].values() for s in v)
             for p, r in data for n in P.JUDGE}
    raws = [G.read_json(p) for p in sorted((G.OUT / "llm").glob("raw_*.json"))]
    outputs = [o for raw in raws for o in raw["outputs"]]
    calls = dict(files=len(raws), prompts=len(outputs),
                 batches=sum(len(raw["batches"]) for raw in raws),
                 cut=sum(not o["ended"] for o in outputs))
    rows = [[c, p] + [" / ".join(str(counts[p, r][c][k]) for r in G.REPS)
                      for k in ("before", "unique", "kept")]
            for c in classes for p in G.PROMPTS]
    return rows, data, match, calls


def partial_conclusions():
    """The conclusion section of PARTIAL.md, word for word."""
    path = P.OUT / "PARTIAL.md"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf8").split("\n")
    start = next(i for i, s in enumerate(lines) if s.startswith("## 结论"))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return [s for s in lines[start + 1:end] if s.strip()]


# ------------------------------------------------------------------ report
def main():
    s = G.verify_frozen()
    ps = partial_frozen()
    info = {n: P.load_table(n) for n in P.JUDGE}
    classes = info[P.JUDGE[0]][0]
    assert all(info[n][0] == classes for n in P.JUDGE)
    K = len(classes)
    tables = [(info[n][1], info[n][3]) for n in P.JUDGE]
    preds = [predictions(n, ps, s) for n in P.JUDGE]
    f1, acc = {}, {}
    for t, (y, _) in enumerate(tables):
        for m in SHOWN:
            f1[t, m] = PR.f1_per_rep(y, preds[t][m], K)
            acc[t, m] = (preds[t][m] == y).mean(axis=(1, 2))
    mean_f1 = {m: float((f1[0, m].mean() + f1[1, m].mean()) / 2) for m in SHOWN}
    mean_acc = {m: float((acc[0, m].mean() + acc[1, m].mean()) / 2) for m in SHOWN}

    compare = PR.Comparer(tables, preds, K)
    v1 = compare(A, B)
    failed, branch = verdict(v1)
    other = {f"{a} − {b}": compare(a, b, test=False) for a, b in DESCRIPTIVE}
    md, ci = PR.md, PR.ci
    n_units = len(G.REPS) * len(P.JUDGE)

    L = ["# 服务器用大模型生成训练数据（V1）：结果", "",
         f"按 SERVER_GEN_PLAN.md（冻结方案）。只用合成数据；大模型 qwen3。selected.json 冻结于 {s['frozen_at']}。",
         "方案写于看过 PARTIAL 全部成绩之后，判定表是用过的：这是稳健性检查，不是独立确认，论文须写明。", "",
         "## 结论（按事先定下的规则）", "", "- " + RULES[branch], "- " + FIXED, ""]
    old = partial_conclusions()
    if old:
        L += ["PARTIAL 的结论原文：", ""] + old + [""]

    L += [f"## 判定（m={M}）", "",
          f"差 = A − B，Macro-F1（{K} 类），两表平均。95% CI 与 p：按商户组，{PR.N_RESAMPLE} 次（种子 "
          f"{PR.BOOT_SEED} / {PR.PERM_SEED}）。敏感性 CI 另对重复有放回重抽样。单项检验，不做 Holm。"
          f"SYN-CLS = SYN-{s['prompt']}（开发集选中）。", ""]
    L += md(["假设", "A − B", "差", "95% CI", "敏感性 CI", "p", "lt_p1 差", "lt_p2 差",
             f"表×重复差>0（共 {n_units}）", "判定"],
            [[f"V1 {TITLE}", f"{A} − {B}", f"{v1['diff']:+.4f}", ci(v1), ci(v1, "slo", "shi"),
              f"{v1['p']:.4f}", f"{v1['per'][0]:+.4f}", f"{v1['per'][1]:+.4f}", v1["positive"],
              "过" if not failed else "不过（" + "、".join(failed) + "）"]])
    L += md(["表", "各重复的差"],
            [[n, " / ".join(f"{v:+.4f}" for v in v1["rep_table"][t])] for t, n in enumerate(P.JUDGE)])

    L += ["## 描述性比较（不做检验，不能替代判定）", ""]
    L += md(["A − B", "差", "95% CI", "敏感性 CI", "lt_p1 差", "lt_p2 差", f"正的个数（共 {n_units}）"],
            [[name, f"{c['diff']:+.4f}", ci(c), ci(c, "slo", "shi"), f"{c['per'][0]:+.4f}",
              f"{c['per'][1]:+.4f}", c["positive"]] for name, c in other.items()])
    L += [f"FUSE = {FED} 与 SYN-CLS 概率的算术平均（同一重复）。即使差为正也只是事先写明的描述；"
          "若要据此立论，须另写方案并用新数据。", ""]

    L += ["## 各方法", "", "各重复平均；LOCAL-S 为 m 个单独模型的平均。CEN-S、SUP-S 为 m=4，仅作参考。", ""]
    L += md(["方法", "Macro-F1 lt_p1", "Macro-F1 lt_p2", "Macro-F1 平均", "Acc lt_p1", "Acc lt_p2",
             "Acc 平均"],
            [[m] + [f"{f1[t, m].mean():.4f}" for t in (0, 1)] + [f"{mean_f1[m]:.4f}"]
             + [f"{acc[t, m].mean():.4f}" for t in (0, 1)] + [f"{mean_acc[m]:.4f}"] for m in SHOWN])

    sec = [secondary(n, preds[t]) for t, n in enumerate(P.JUDGE)]
    L += [f"## 覆盖（m={M}）", "",
          "已覆盖 = 该折 S 的训练数据含该类（真实标签）。合并召回率，先按表、重复计算再平均。"
          "SYN-CLS 不用客户端数据，此分组对它只是同一批测试行的划分。", ""]
    L += md(["方法", "已覆盖类召回率", "未覆盖类召回率"],
            [[m] + [nanmean(v) for v in np.concatenate([sec[t][0][m] for t in range(2)]).T]
             for m in FOCUS])
    L += [f"## U 客户端视角（m={M}）", "",
          "每个 U 客户端按自己训练数据的真实类别比例加权该折各类召回率，对 U、折、重复、表平均。", ""]
    L += md(["方法", "加权召回率"],
            [[m, nanmean([x for t in range(2) for x in sec[t][1][m]])] for m in FOCUS])

    all_classes = P.load_table(P.DEV)[0]
    rows, data, match, calls = generation_stats(all_classes)
    L += ["## 生成数据", "",
          f"每格依次为重复 {' / '.join(map(str, G.REPS))}。去重前 = 清理后的行数；去重后 = 按小写去重；"
          f"最终 = 前 {G.KEEP} 条。判定只用其中 {K} 类。", ""]
    L += md(["类别", "提示", "去重前", "去重后", "最终"], rows)
    L += ["与判定表描述小写完全相同的生成条数（事后计数，不据此删改；含全部类别）。", ""]
    L += md(["提示", "重复", "生成总条数"] + [f"与 {n} 相同" for n in P.JUDGE],
            [[p, r, sum(map(len, data[p, r].values()))] + [match[p, r, n] for n in P.JUDGE]
             for p, r in data])

    n_par, mb = PR.model_mb(K)
    L += ["## 成本", "",
          f"服务器调用：{calls['prompts']} 次单类别生成（{calls['files']} 次按批调用，实际批次 "
          f"{calls['batches']}），其中 {calls['cut']} 次未以结束符收尾。两版提示与全部重复都计入。",
          f"每客户端下载一次模型：参数 {n_par:,} 个，约 {mb:.2f} MB；不上传任何数据。", ""]

    L += ["## 开发集上的选择（lt_dev 全表，16 类，5 个重复平均 Macro-F1）", ""]
    L += md(["提示", "lr", "轮数", "Macro-F1", "选中"],
            [[p, f"{v['lr']:g}", v["rounds"], f"{v['f1']:.4f}", "SYN-CLS" if p == s["prompt"] else ""]
             for p, v in s["per_prompt"].items()])
    L += md(["提示", "lr", "轮数", "Macro-F1"],
            [[x["prompt"], f"{x['lr']:g}", x["rounds"], f"{x['f1']:.4f}"] for x in s["dev_scores"]])

    L += ["## 局限", "",
          "- 判定表已用过，且与 lt_dev 同一合成来源。",
          "- 该合成数据多为知名美国商户，qwen3 很可能认识，因此对 SYN-CLS 有利；在本地小商户为主的"
          "真实数据上未必如此，本实验不能回答。",
          "- 5 组生成数据在两张表上共用，两表的 SYN 结果不完全独立。",
          "- 只有一个大模型；生成质量受其限制，更大的服务器模型可能更强。", ""]
    (G.OUT / "SERVER_GEN.md").write_text("\n".join(L), encoding="utf8")

    with open(G.OUT / "summary.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "table", "name", "macro_f1", "accuracy", "diff", "ci_lo", "ci_hi",
                    "sens_lo", "sens_hi", "p", "holm_p", "positive", "passed"])
        for t, n in enumerate(P.JUDGE):
            for m in SHOWN:
                for i, r in enumerate(G.REPS):
                    w.writerow([f"method_rep{r}", n, m, f1[t, m][i], acc[t, m][i]] + [""] * 9)
        for m in SHOWN:
            w.writerow(["method", "mean", m, mean_f1[m], mean_acc[m]] + [""] * 9)
        w.writerow(["hypothesis", "mean", "V1", "", "", v1["diff"], v1["lo"], v1["hi"], v1["slo"],
                    v1["shi"], v1["p"], "", v1["positive"], not failed])
        for name, c in other.items():
            w.writerow(["comparison", "mean", name.replace("−", "-"), "", "", c["diff"], c["lo"],
                        c["hi"], c["slo"], c["shi"], "", "", c["positive"], ""])
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
