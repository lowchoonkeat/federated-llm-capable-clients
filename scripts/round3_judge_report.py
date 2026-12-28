"""results_v4/ROUND3_JUDGE.md from judge_runs.csv (round 3, stage 2)."""
import csv
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from scipy.stats import wilcoxon

import round3_judge as J
from round1 import config_json
from round2_report import bootstrap

PRIMARY = ("A3", "B3", "AB3-noA", "AB3-noB", "LLM-note")
DESCRIPTIVE = ("LLM-note", "B3", "LLM0", "SUP")          # AB3-noA minus these, not judged
ALL_SEEDS = J.SEEDS["lt_j1"] + J.SEEDS["lt_j2"]


def holm(p):
    order = np.argsort(p, kind="stable")
    out, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def per_seed(x, fmt="{:.3f}"):
    return " / ".join(fmt.format(v) for v in x)


def main(csv_path=None, out_path=None):
    with open(csv_path or J.CSV, newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    cfgs = J.configs()
    res = {}
    for m, c in cfgs.items():
        r = {int(x["seed"]): x for x in rows if x["method"] == m and x["config"] == config_json(c)}
        assert sorted(r) == list(ALL_SEEDS), (m, sorted(r))
        res[m] = [r[s] for s in ALL_SEEDS]
    assert len(rows) == 90

    def val(m, k):
        return np.asarray([float(x[k]) for x in res[m]])

    def diff_row(a, b):
        d = val(a, "macro_f1") - val(b, "macro_f1")
        mean, lo, hi, wins = bootstrap(d)
        return d, [f"{a} − {b}", f"{mean:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]", f"{wins}/10",
                   f"{d[:5].mean():+.4f}", f"{d[5:].mean():+.4f}", per_seed(d, "{:+.3f}")]

    head = ["比较", "均值差", "bootstrap 95% CI", "胜出", "lt_j1 平均差", "lt_j2 平均差",
            "逐种子差 120–129"]
    out = ["# 第 3 轮 阶段 2 判定（lt_j1 种子 120–124，lt_j2 种子 125–129；配置冻结）", "",
           "判定集来自同一合成生成器，仅商户组是新的，不能代替真实数据上的确认。", "",
           "## 各方法", ""]
    body = []
    for m in cfgs:
        x = val(m, "macro_f1")
        total, test = val(m, "llm_calls").mean(), val(m, "test_llm_calls").mean()
        n = val(m, "n_pred_classes")
        body.append([m, f"{x.mean():.3f}±{x.std(ddof=1):.3f}", per_seed(x),
                     f"{x[:5].mean():.3f}", f"{x[5:].mean():.3f}",
                     f"{val(m, 'accuracy').mean():.3f}", f"{total:.0f}", f"{total - test:.0f}",
                     f"{test:.0f}", f"{n.min():.0f}–{n.max():.0f}"])
    out += table(["方法", "Macro-F1 均值±SD", "逐种子 120–129", "lt_j1 均值", "lt_j2 均值",
                  "Accuracy", "LLM 总", "训练", "测试", "预测类别数"], body)

    out += ["## AB3 减其余各方法（bootstrap 10000 次，seed 0）", ""]
    out += table(head, [diff_row("AB3", m)[1] for m in cfgs if m != "AB3"])

    out += ["## 主要判定（5 项）", "",
            "通过 = CI 下限 > 0 且 ≥8/10 且 双侧 Wilcoxon（5 项内 Holm 校正）p < 0.05 且 "
            "lt_j1、lt_j2 平均差都 > 0。", ""]
    diffs = [val("AB3", "macro_f1") - val(m, "macro_f1") for m in PRIMARY]
    raw = np.asarray([wilcoxon(d).pvalue for d in diffs])
    body, verdicts = [], []
    for m, d, p, q in zip(PRIMARY, diffs, raw, holm(raw)):
        _, lo, _, wins = bootstrap(d)
        checks = [lo > 0, wins >= 8, q < 0.05, d[:5].mean() > 0 and d[5:].mean() > 0]
        verdicts.append(all(checks))
        yn = ["是" if c else "否" for c in checks]
        body.append([f"AB3 > {m}", f"{d.mean():+.4f}", f"{lo:+.4f} ({yn[0]})",
                     f"{wins}/10 ({yn[1]})", f"{p:.4f}", f"{q:.4f} ({yn[2]})",
                     f"{d[:5].mean():+.4f} / {d[5:].mean():+.4f} ({yn[3]})",
                     "通过" if verdicts[-1] else "**不通过**"])
    out += table(["条件", "均值差", "CI 下限", "胜出", "原始 p", "Holm p", "lt_j1 / lt_j2",
                  "判定"], body)
    out += [f"**总判定：{sum(verdicts)}/5 通过，"
            f"{'通过' if all(verdicts) else '不通过'}。**", ""]

    out += ["## AB3-noA 的描述统计（不作判定）", ""]
    out += table(head, [diff_row("AB3-noA", m)[1] for m in DESCRIPTIVE])
    out += [f"CSV 行数：{len(rows)}。"]
    text = "\n".join(out)
    pathlib.Path(out_path or J.OUT / "ROUND3_JUDGE.md").write_text(text, encoding="utf8")
    sys.stdout.reconfigure(encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
