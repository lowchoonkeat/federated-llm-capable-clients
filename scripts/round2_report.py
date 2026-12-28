"""Tables, statistics and verdicts of round 2 from results_v3/ (dev_runs.csv, selected.json).
Prints Markdown; reads only results_v3/."""
import csv
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from round1 import config_json
from round2 import JUDGE_SEEDS, OUT, TUNE_SEEDS, cfg_of, round1_selected, tune_grids

CONTROLS = ("A2", "B2", "AB2-noA", "AB2-noB")


def bootstrap(diff, n=10000, seed=0):
    """Mean difference, percentile 95% CI over seeds, number of seeds with diff > 0."""
    d = np.asarray(diff, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), int((d > 0).sum())


def passes(diff):
    _, lo, _, wins = bootstrap(diff)
    return lo > 0 and wins >= 8


def table(head, body):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for line in body:
        print("| " + " | ".join(str(c) for c in line) + " |")
    print()


def main():
    sys.stdout.reconfigure(encoding="utf8")
    rows = list(csv.DictReader(open(OUT / "dev_runs.csv", newline="", encoding="utf8")))
    sel = json.loads((OUT / "selected.json").read_text(encoding="utf8"))

    def get(stage, method, cfg, seeds):
        j = config_json(cfg)
        r = {int(x["seed"]): x for x in rows
             if x["stage"] == stage and x["method"] == method and x["config"] == j}
        assert sorted(r) == list(seeds), (stage, method, sorted(r))
        return [r[s] for s in seeds]

    def val(r, k):
        return np.asarray([float(x[k]) for x in r])

    def ms(a, f=".3f"):
        return f"{a.mean():{f}}±{a.std(ddof=1):{f}}"

    def per(a, f=".3f"):
        return " / ".join(format(v, f) for v in a)

    print("## 调参（种子 100/101/102）\n")
    keys = {"AB2": ["clean_agree", "note_feature"], "A2": ["prior_adjust", "noisy_kl"],
            "B2": ["note_dropout", "agg"]}
    for m, grid in tune_grids(round1_selected()).items():
        chosen = cfg_of(sel["chosen"][m])
        print(f"### {m}\n")
        table(keys[m] + ["Macro-F1 均值±SD", "种子 100/101/102", "Accuracy", "LLM 调用", "选中"],
              [[*(getattr(c, k) for k in keys[m]),
                ms(val(get("tune", m, c, TUNE_SEEDS), "macro_f1")),
                per(val(get("tune", m, c, TUNE_SEEDS), "macro_f1")),
                ms(val(get("tune", m, c, TUNE_SEEDS), "accuracy")),
                f"{val(get('tune', m, c, TUNE_SEEDS), 'llm_calls').mean():.0f}",
                "是" if c == chosen else ""] for c in grid])

    res = {m: get("judge", m, cfg_of(c), JUDGE_SEEDS) for m, c in sel["judge"].items()}
    print("## 判定阶段（种子 110–119，配置冻结）\n")
    table(["方法", "Macro-F1 均值±SD", "逐种子 110–119", "Accuracy", "去重描述 Macro-F1",
           "预测类别数（最少–最多）"],
          [[m, ms(val(r, "macro_f1")), per(val(r, "macro_f1")), ms(val(r, "accuracy")),
            ms(val(r, "desc_macro_f1")),
            f"{val(r, 'n_pred_classes').min():.0f}–{val(r, 'n_pred_classes').max():.0f}"]
           for m, r in res.items()])

    ab = val(res["AB2"], "macro_f1")
    print("## AB2 减各方法（Macro-F1；bootstrap 10000 次，seed 0）\n")
    body = []
    for m, r in res.items():
        if m == "AB2":
            continue
        d = ab - val(r, "macro_f1")
        mean, lo, hi, wins = bootstrap(d)
        body.append([f"AB2 − {m}", f"{mean:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]", f"{wins}/{len(d)}",
                     per(d, "+.3f")])
    table(["比较", "均值差", "95% CI", "胜出种子", "逐种子差 110–119"], body)

    print("## LLM 调用数（每次运行的均值；逻辑调用，缓存命中也计）\n")
    table(["方法", "总调用", "训练调用", "测试调用", "测试打标", "测试 Auto-Note"],
          [[m, f"{val(r, 'llm_calls').mean():.0f}",
            f"{(val(r, 'llm_calls') - val(r, 'test_llm_calls')).mean():.0f}",
            f"{val(r, 'test_llm_calls').mean():.0f}", f"{val(r, 'test_label_calls').mean():.0f}",
            f"{val(r, 'test_note_calls').mean():.0f}"] for m, r in res.items()])

    print("## 四项判定（CI 下限 > 0 且 ≥8/10）\n")
    body, ok = [], True
    for m in CONTROLS:
        d = ab - val(res[m], "macro_f1")
        mean, lo, _, wins = bootstrap(d)
        p = passes(d)
        ok &= p
        body.append([f"AB2 > {m}", f"{mean:+.4f}", f"{lo:+.4f}", f"{wins}/10",
                     "通过" if p else "**不通过**"])
    table(["条件", "均值差", "CI 下限", "胜出", "判定"], body)
    print(f"**进入 D1 的条件{'全部满足' if ok else '不满足'}。**\n")

    print("## GMM 启动轮诊断（判定阶段；仅诊断）\n")
    table(["方法", "判干净比例", "干净组伪标签正确率", "噪声组伪标签正确率"],
          [[m, ms(val(r, "gmm_clean_frac"), ".2f"), ms(val(r, "gmm_acc_clean"), ".2f"),
            ms(val(r, "gmm_acc_noisy"), ".2f")]
           for m, r in res.items() if r[0]["gmm_round"]])
    print(f"CSV 行数：{len(rows)}（调参 {sum(x['stage'] == 'tune' for x in rows)}，"
          f"判定 {sum(x['stage'] == 'judge' for x in rows)}）")


if __name__ == "__main__":
    main()
