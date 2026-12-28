"""Tables, statistics and verdicts of the D1 confirmation -> results_d1_confirm/CONFIRM.md."""
import csv
import pathlib
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import round2
from confirm_d1 import CSV, OUT, SEEDS, STAGE, frozen
from round1 import config_json
from round2_report import CONTROLS, bootstrap


def holm(p):
    order = np.argsort(p, kind="stable")
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def main():
    sha, configs = frozen()
    rows = list(csv.DictReader(open(CSV, newline="", encoding="utf8")))
    keys = [(r["stage"], r["method"], r["config"], int(r["seed"])) for r in rows]
    expected = {(STAGE, m, config_json(c), s) for m, c in configs.items() for s in SEEDS}
    assert len(keys) == len(set(keys)) == 140 and set(keys) == expected
    preds = list((OUT / "preds").glob("*.npz"))
    assert len(preds) == 140
    res = {m: sorted((r for r in rows if r["method"] == m), key=lambda r: int(r["seed"]))
           for m in configs}

    out = []

    def table(head, body):
        out.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        out.extend("| " + " | ".join(str(c) for c in line) + " |" for line in body)
        out.append("")

    def val(m, k):
        return np.asarray([float(x[k]) for x in res[m]])

    def ms(a, f=".3f"):
        return f"{a.mean():{f}}±{a.std(ddof=1):{f}}"

    def per(a, f=".3f"):
        return " / ".join(format(v, f) for v in a)

    ab = val("AB2", "macro_f1")
    diffs = {m: ab - val(m, "macro_f1") for m in configs if m != "AB2"}
    stats = {m: bootstrap(d) for m, d in diffs.items()}
    pv = [float(wilcoxon(diffs[m], alternative="two-sided").pvalue) for m in CONTROLS]
    adj = holm(pv)
    ok = {m: stats[m][1] > 0 and stats[m][3] >= 8 and adj[i] < 0.05 for i, m in enumerate(CONTROLS)}

    out.append("# D1 确认结果（20 客户端，α=0.3，qwen3，种子 10–19，只跑一次）\n")
    out.append("## 主要判定（CI 下限 > 0、≥8/10、Holm 校正后双侧 Wilcoxon p < 0.05；4 项内校正）\n")
    table(["条件", "均值差", "95% CI", "胜出种子", "Wilcoxon p", "Holm p", "判定"],
          [[f"AB2 > {m}", f"{stats[m][0]:+.4f}", f"[{stats[m][1]:+.4f}, {stats[m][2]:+.4f}]",
            f"{stats[m][3]}/10", f"{pv[i]:.5f}", f"{adj[i]:.5f}", "通过" if ok[m] else "**不通过**"]
           for i, m in enumerate(CONTROLS)])
    if all(ok.values()):
        out.append("**总结论：四项全部通过。**\n")
    else:
        out.append("**总结论：未全部通过（不通过：" + "、".join(m for m in ok if not ok[m]) +
                   "）。不得写“A+B 优于只用 A 和只用 B”。**\n")

    out.append("## 各方法成绩\n")
    table(["方法", "Macro-F1 均值±SD", "逐种子 10–19", "Accuracy", "desc_macro_f1"],
          [[m, ms(val(m, "macro_f1")), per(val(m, "macro_f1")), ms(val(m, "accuracy")),
            ms(val(m, "desc_macro_f1"))] for m in configs])

    out.append("## AB2 减其余方法（Macro-F1；bootstrap 10000 次，seed 0）\n")
    out.append("四项主要比较之外均为次要比较，只报告，不作判定。\n")
    table(["比较", "类别", "均值差", "95% CI", "胜出种子", "逐种子差 10–19"],
          [[f"AB2 − {m}", "主要" if m in CONTROLS else "次要", f"{s[0]:+.4f}",
            f"[{s[1]:+.4f}, {s[2]:+.4f}]", f"{s[3]}/10", per(diffs[m], "+.3f")]
           for m, s in stats.items()])

    out.append("## 胜过 AB2 的情形\n")
    above = [m for m, s in stats.items() if s[0] < 0]
    out.append("均值高于 AB2 的方法：" + ("；".join(
        f"{m}（AB2 − {m} = {stats[m][0]:+.4f}，CI [{stats[m][1]:+.4f}, {stats[m][2]:+.4f}]）"
        for m in above) if above else "无") + "。\n")
    lost = [f"{m}：种子 " + "、".join(f"{s}（{d:+.3f}）" for s, d in zip(SEEDS, diffs[m]) if d < 0)
            for m in diffs if (diffs[m] < 0).any()]
    out.append("单个种子上高于 AB2 的情形：\n" if lost else "单个种子上也没有方法高于 AB2。\n")
    out.extend(f"- {x}" for x in lost)
    out.append("")

    out.append("## LLM 调用数（每次运行的均值；逻辑调用，缓存命中也计）\n")
    table(["方法", "总调用", "训练调用", "测试调用"],
          [[m, f"{val(m, 'llm_calls').mean():.0f}",
            f"{(val(m, 'llm_calls') - val(m, 'test_llm_calls')).mean():.0f}",
            f"{val(m, 'test_llm_calls').mean():.0f}"] for m in configs])

    out.append("## GMM 启动轮诊断（仅诊断，不参与判定）\n")
    table(["方法", "判干净比例", "干净组伪标签正确率", "噪声组伪标签正确率"],
          [[m, ms(val(m, "gmm_clean_frac"), ".2f"), ms(val(m, "gmm_acc_clean"), ".2f"),
            ms(val(m, "gmm_acc_noisy"), ".2f")] for m in configs if res[m][0]["gmm_round"]])

    log = (OUT / "confirm.log").read_text(encoding="utf8", errors="replace")
    out.append("## 运行与核对\n")
    out.append(f"- runs.csv {len(rows)} 行，无重复，与 14 配置 × 10 种子一一对应；preds {len(preds)} 个。")
    out.append(f"- 源码哈希 {round2.code_sha()}，与 results_v3/selected.json 一致（{sha == round2.code_sha()}）。")
    out.append(f"- 日志中启动次数 {log.count('=== start')}，Traceback 次数 {log.count('Traceback')}，"
               f"完成标记 {'有' if 'ALL DONE' in log else '无'}。\n")
    out.append("## 局限\n")
    out.append("- 设计者看过第一版 D1（种子 0–9）成绩；种子 10–19 来自同一批交易；D1 是单一账户的仿真客户端。")
    out.append("- SUP 使用真实训练标签，是参照上界，不是可比的无监督方法。")
    out.append("\n## 偏差、报错与重启\n")
    out.append("- 只启动一次，无续跑、无重启；140/140 组在 19:56 至 23:35（2026-12-26）间完成。")
    out.append("- 脚本以退出码 1 结束：140 组全部写完、源码哈希断言通过之后，末尾“受保护文件未变”断言失败，"
               "所以日志没有 ALL DONE。765 个受监控文件中只有 IMPROVEMENT.md 变化（mtime 23:18:45）。"
               "已核实是纯追加：当前文件前 9979 字节的 SHA-256 等于运行前值；追加内容为“第 3 轮候选”一节。"
               "不是本实验脚本写入的；D1 确认方案一节未变。results/、results_v2/、results_v3/、tests/、"
               "PROTOCOL.md、src/、冻结脚本均与运行前一致。未重跑，未改动清单。")
    out.append("- 该追加节写明：登记第 3 轮候选时，已有人看过尚未跑完的 D1 部分成绩（种子 18）。"
               "本次配置与判定规则在运行前已冻结，未因此改动。")
    out.append("- LLM 响应缓存（data/llm_cache.sqlite）未清空；LLM0、LLM-note 的提示可命中缓存（单次记录耗时 0 秒），"
               "调用数按逻辑调用计，缓存命中也计。")
    out.append("- 运行后 pytest -q tests：44 passed。")
    (OUT / "CONFIRM.md").write_text("\n".join(out) + "\n", encoding="utf8")
    print("written", OUT / "CONFIRM.md")


if __name__ == "__main__":
    main()
