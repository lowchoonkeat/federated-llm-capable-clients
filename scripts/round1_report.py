"""Tables of results_v2/ROUND1.md from results_v2/dev_runs.csv (reads nothing else).
Prints Markdown; `python scripts/round1_report.py > tables.md`."""
import csv
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scripts.round1 import (CSV, SEEDS, Config, ablation_configs, config_json, final_configs,
                            phase1_grid, phase2_grids)

sys.stdout.reconfigure(encoding="utf8")
ROWS = list(csv.DictReader(open(CSV, newline="", encoding="utf8")))


def rows(stage, method, cfg):
    j = config_json(cfg)
    r = {int(x["seed"]): x for x in ROWS
         if x["stage"] == stage and x["method"] == method and x["config"] == j}
    assert sorted(r) == list(SEEDS), (stage, method, sorted(r))
    return [r[s] for s in SEEDS]


def val(r, k):
    return np.asarray([float(x[k]) for x in r])


def ms(a):
    return f"{a.mean():.3f}±{a.std(ddof=1):.3f}"


def per(a, fmt=".3f"):
    return " / ".join(format(v, fmt) for v in a)


def table(head, body):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for line in body:
        print("| " + " | ".join(str(c) for c in line) + " |")
    print()


sel = json.loads((CSV.parent / "selected.json").read_text(encoding="utf8"))


def cfg_of(d):
    return Config(**{**d, "cycles": tuple(d["cycles"])})


shared = cfg_of(sel["shared"])
chosen = {m: cfg_of(sel[m]) for m in ("A-Fed", "B-Auto", "AB")}

print("## 阶段 1：共享训练设置（ZSD-FedAvg）\n")
table(["rounds", "lr", "epochs", "Macro-F1 均值±SD", "种子 100/101/102", "预测类别数", "选中"],
      [[c.rounds, c.lr, c.epochs, ms(val(rows("p1", "ZSD-FedAvg", c), "macro_f1")),
        per(val(rows("p1", "ZSD-FedAvg", c), "macro_f1")),
        per(val(rows("p1", "ZSD-FedAvg", c), "n_pred_classes"), ".0f"),
        "是" if c == shared else ""] for c in phase1_grid()])

print("## 阶段 2：方法网格\n")
for m, grid in phase2_grids(shared).items():
    print(f"### {m}\n")
    keys = ["b_entropy", "note_dropout"] if m == "B-Auto" else ["prior_adjust", "noisy_kl"]
    table(keys + ["Macro-F1 均值±SD", "种子 100/101/102", "Accuracy", "LLM 调用（均值）", "选中"],
          [[getattr(c, keys[0]), getattr(c, keys[1]), ms(val(rows("p2", m, c), "macro_f1")),
            per(val(rows("p2", m, c), "macro_f1")), ms(val(rows("p2", m, c), "accuracy")),
            f"{val(rows('p2', m, c), 'llm_calls').mean():.0f}",
            "是" if c == chosen[m] else ""] for c in grid])

fin = final_configs(shared, chosen)
final = {"LLM0": rows("final", "LLM0", fin["LLM0"]),
         "ZSD-FedAvg": rows("final", "ZSD-FedAvg", fin["ZSD-FedAvg"]),
         **{m: rows("p2", m, chosen[m]) for m in chosen},
         **{m: rows("final", m, fin[m]) for m in ("ZSD+fuse", "A-Fed+fuse", "B-Auto+fuse", "SUP")}}

print("## 最终对比\n")
table(["方法", "Macro-F1 均值±SD", "种子 100/101/102", "Accuracy", "去重描述 Macro-F1", "预测类别数"],
      [[m, ms(val(r, "macro_f1")), per(val(r, "macro_f1")), ms(val(r, "accuracy")),
        ms(val(r, "desc_macro_f1")), per(val(r, "n_pred_classes"), ".0f")] for m, r in final.items()])

print("## LLM 调用数（每次运行，种子 100/101/102）\n")
table(["方法", "总调用", "测试阶段合计", "测试打标", "测试 Auto-Note"],
      [[m] + [per(val(r, k), ".0f") for k in
              ("llm_calls", "test_llm_calls", "test_label_calls", "test_note_calls")]
       for m, r in final.items()])

print("## 消融（基于选中的 AB 配置）\n")
ab = val(final["AB"], "macro_f1")
abl = {"AB（完整）": final["AB"],
       **{m: rows("ablation", m, c) for m, c in ablation_configs(chosen["AB"]).items()}}
table(["版本", "Macro-F1 均值±SD", "种子 100/101/102", "相对 AB（均值差）", "LLM 调用（均值）"],
      [[m, ms(val(r, "macro_f1")), per(val(r, "macro_f1")),
        f"{val(r, 'macro_f1').mean() - ab.mean():+.3f}", f"{val(r, 'llm_calls').mean():.0f}"]
       for m, r in abl.items()])

print("## 进入 D1 确认的门槛\n")
body, passed = [], True
for m in ("A-Fed", "B-Auto", "ZSD+fuse", "A-Fed+fuse", "B-Auto+fuse"):
    d = ab - val(final[m], "macro_f1")
    passed &= bool(d.mean() > 0)
    body.append([f"AB − {m}", f"{d.mean():+.4f}", per(d, "+.3f"), "是" if d.mean() > 0 else "否"])
table(["比较", "均值差", "逐种子差 100/101/102", "均值上 AB 更高"], body)
print(f"**门槛{'满足' if passed else '不满足'}。**\n")

print("## GMM 启动轮诊断（仅诊断；真值只在脚本外层使用）\n")
gm = [("A-Fed（选中）", final["A-Fed"]), ("AB（选中）", final["AB"]),
      *[(f"{m} prior={c.prior_adjust} kl={c.noisy_kl}", rows("p2", m, c))
        for m, g in phase2_grids(shared).items() if m != "B-Auto" for c in g]]
table(["运行", "启动轮", "判干净比例", "干净组伪标签正确率", "噪声组伪标签正确率"],
      [[n, r[0]["gmm_round"], per(val(r, "gmm_clean_frac"), ".2f"), per(val(r, "gmm_acc_clean"), ".2f"),
        per(val(r, "gmm_acc_noisy"), ".2f")] for n, r in gm])

p1 = val(rows("p1", "ZSD-FedAvg", shared), "macro_f1")
print("跨进程复现核对（final 的 ZSD-FedAvg 与阶段 1 选中行逐种子一致）：",
      bool(np.array_equal(p1, val(final["ZSD-FedAvg"], "macro_f1"))))
print(f"\nCSV 行数：{len(ROWS)}")
