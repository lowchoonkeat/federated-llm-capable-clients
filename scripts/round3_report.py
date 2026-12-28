"""results_v4/ROUND3_DEV.md from results_v4/dev_runs.csv (round 3, stage 1)."""
import json
import pathlib
from dataclasses import asdict
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np

import round3 as R3
from round3 import R
from src import data as D

R.OUT, R.CSV = R3.OUT, R3.OUT / "dev_runs.csv"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def col(rows, key):
    return np.asarray([float(r[key]) for r in rows])


def per_seed(x, fmt="{:.3f}"):
    return " / ".join(fmt.format(v) for v in x)


def label(m, c):
    if m.startswith("LLM"):
        return m
    return f"{m} la={c.la:g}" + ("" if m == "SUP" else f" test={int(c.test_budget * 100)}%")


def main():
    grids = R3.grids()
    sel = json.loads((R3.OUT / "selected.json").read_text(encoding="utf8"))
    chosen = {m: next(c for c in g if asdict(c) == {**sel["chosen"][m],
                                                     "cycles": tuple(sel["chosen"][m]["cycles"])})
              for m, g in grids.items()}
    f1 = {(m, c): col(R3.scores(m, c), "macro_f1") for m, g in grids.items() for c in g}
    assert len(f1) == 20 and len(R.read_rows()) == 60
    out = ["# 第 3 轮 阶段 1（lt_dev，种子 100/101/102）", "",
           "开发集结果，用于选配置；不是确认性证据。LLM 调用数为每次运行的逻辑调用（缓存命中也计），"
           "取 3 种子均值；训练调用 = 总数 - 测试。", "", "## 全部 20 个配置", ""]
    rows = []
    for m, g in grids.items():
        for c in g:
            r = R3.scores(m, c)
            x = f1[m, c]
            total, test = col(r, "llm_calls").mean(), col(r, "test_llm_calls").mean()
            gmm = "-"
            if r[0]["gmm_clean_frac"] != "":
                gmm = " / ".join("{:.3f}".format(np.mean([float(q[k]) for q in r if q[k] != ""]))
                                 for k in ("gmm_clean_frac", "gmm_acc_clean", "gmm_acc_noisy"))
            rows.append([label(m, c) + (" **(选中)**" if c == chosen[m] else ""),
                         f"{x.mean():.3f}±{x.std(ddof=1):.3f}", per_seed(x),
                         f"{col(r, 'accuracy').mean():.3f}", f"{total:.0f}", f"{total - test:.0f}",
                         f"{test:.0f}", per_seed(col(r, "n_pred_classes"), "{:.0f}"), gmm])
    out += table(["配置", "Macro-F1 均值±SD", "逐种子", "Accuracy", "LLM 总", "训练", "测试",
                  "预测类别数", "GMM 干净比例 / 干净组标签准确率 / 噪声组标签准确率"], rows)

    out += ["## 选中配置", ""]
    out += table(["方法", "配置", "平均 Macro-F1"],
                 [[m, label(m, c), f"{f1[m, c].mean():.3f}"] for m, c in chosen.items()])

    out += ["## AB3 逐种子差（选中配置对选中配置）", ""]
    ab3 = f1["AB3", chosen["AB3"]]
    rows = []
    for m in ("A3", "B3", "AB3-noA", "LLM-note", "LLM0"):
        d = ab3 - f1[m, chosen[m]]
        rows.append([f"AB3 - {m}", per_seed(d, "{:+.3f}"), f"{d.mean():+.3f}", f"{(d > 0).sum()}/3"])
    out += table(["对比", "种子 100/101/102", "平均差", "AB3 更好"], rows)

    out += ["## 阶段 2 进入条件（AB3 平均高于 A3、B3、AB3-noA、LLM-note）", ""]
    checks = {m: ab3.mean() > f1[m, chosen[m]].mean() for m in ("A3", "B3", "AB3-noA", "LLM-note")}
    out += table(["对照", "AB3 更高"], [[m, "是" if v else "否"] for m, v in checks.items()])
    out += [f"**结论：{'满足' if all(checks.values()) else '不满足'}进入阶段 2 的条件。**", ""]

    out += ["## la 开关与融合比例的效应（配对差，逐种子后平均）", "",
            "每格为另一个开关固定时的平均差。", ""]
    rows = []
    for m in R3.GRID_METHODS:
        g = {(c.la, c.test_budget): f1[m, c] for c in grids[m]}
        la = [g[1.0, t] - g[0.0, t] for t in R3.BUDGETS]
        tb = [g[a, 1.0] - g[a, 0.3] for a in R3.LA]
        rows.append([m, *(f"{d.mean():+.3f}" for d in la), f"{np.mean(la):+.3f}",
                     *(f"{d.mean():+.3f}" for d in tb), f"{np.mean(tb):+.3f}"])
    s = {c.la: f1["SUP", c] for c in grids["SUP"]}
    rows.append(["SUP", "-", "-", f"{(s[1.0] - s[0.0]).mean():+.3f}", "-", "-", "-"])
    out += table(["方法", "la 1-0 @30%", "la 1-0 @100%", "la 平均", "100%-30% @la=0",
                  "100%-30% @la=1", "融合比例平均"], rows)

    out += ["## lt 数据集结构（只核对结构；lt_j1、lt_j2 未运行任何方法）", ""]
    tables = {n: D.load_table(n) for n in ("lt_dev", "lt_j1", "lt_j2")}
    classes = sorted(tables["lt_dev"]["label"].unique())
    counts = {n: t["label"].value_counts() for n, t in tables.items()}
    out += table(["类别", *tables], [[c, *(counts[n][c] for n in tables)] for c in classes]
                 + [["合计", *(len(t) for t in tables.values())],
                    ["商户组数", *(t["group"].nunique() for t in tables.values())]])
    (R3.OUT / "ROUND3_DEV.md").write_text("\n".join(out), encoding="utf8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
