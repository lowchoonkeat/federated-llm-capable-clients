"""Protocol section 6: summary.csv, tests.csv, RESULTS.md and figures from runs.csv."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.methods import METHODS

ROOT = Path(__file__).resolve().parent
ORDER = list(METHODS)[:7] + ["AB-testcheap"] + list(METHODS)[7:]
PRIMARY = [("H1", "A-Fed"), ("H2", "B-Auto"), ("H3", "ZSD-FedAvg")]
ABLATIONS = ["AB-rand", "AB-ent", "AB-fair", "AB-nonote", "AB-noagg", "AB-noGMM", "AB-testcheap"]
METRICS = ["macro_f1", "accuracy", "desc_macro_f1", "desc_accuracy", "ece", "llm_calls",
           "llm_calls_unique", "test_net_corrections", "train_net_corrections", "mult_abs_dev"]
EXPECTED = {("d1", "qwen3"): ORDER, ("d2", "qwen3"): ORDER,
            ("d1", "qwen25"): ["LLM0", "ZSD-FedAvg", "A-Fed", "B-Auto", "AB", "AB-testcheap", "SUP"]}


def bootstrap_ci(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1.0)
    return out


def compare(table, a, b):
    both = table[[a, b]].dropna()
    d = (both[a] - both[b]).to_numpy()
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, alternative="two-sided").pvalue)
    lo, hi = bootstrap_ci(d)
    return {"a": a, "b": b, "n_seeds": len(d), "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi,
            "seeds_a_better": int((d > 0).sum()), "p_raw": p}


def md(frame):
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def fmt(mean, sd, digits=3):
    if pd.isna(mean):
        return "-"
    return f"{mean:.{digits}f} ± {0 if pd.isna(sd) else sd:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    out = Path(ap.parse_args().results)
    runs = pd.read_csv(out / "runs.csv")
    assert not runs.duplicated(["dataset", "llm", "seed", "method"]).any()

    summary, tests, text = [], [], ["# FedFreeCat (A + B) 结果", "",
        "由 `analyze.py` 从 `runs.csv` 自动生成。主指标：test Macro-F1。p 值只描述协议内（重叠切分）的稳定性。", ""]
    for (ds, llm), g in runs.groupby(["dataset", "llm"], sort=True):
        methods = [m for m in ORDER if m in set(g.method)]
        for m in methods:
            x = g[g.method == m]
            row = {"dataset": ds, "llm": llm, "method": m, "n_seeds": len(x)}
            for k in METRICS:
                row[k + "_mean"], row[k + "_sd"] = x[k].mean(), x[k].std()
            summary.append(row)
        s = pd.DataFrame([r for r in summary if r["dataset"] == ds and r["llm"] == llm])
        seeds = sorted(g.seed.unique())
        text += [f"## {ds.upper()} / {llm}（种子 {seeds[0]}–{seeds[-1]}，train≈{g.n_train.mean():.0f}，"
                 f"test≈{g.n_test.mean():.0f}）", ""]
        missing = [(m, s_) for m in EXPECTED.get((ds, llm), []) for s_ in seeds
                   if not ((g.method == m) & (g.seed == s_)).any()]
        if missing:
            text += [f"**缺失运行 {len(missing)} 个**：{missing[:20]}", ""]
        show = pd.DataFrame({
            "方法": s.method, "n": s.n_seeds,
            "Macro-F1": [fmt(a, b) for a, b in zip(s.macro_f1_mean, s.macro_f1_sd)],
            "Accuracy": [fmt(a, b) for a, b in zip(s.accuracy_mean, s.accuracy_sd)],
            "去重 Macro-F1": [fmt(a, b) for a, b in zip(s.desc_macro_f1_mean, s.desc_macro_f1_sd)],
            "ECE": [fmt(a, b) for a, b in zip(s.ece_mean, s.ece_sd)],
            "LLM 调用": [f"{v:.0f}" for v in s.llm_calls_mean],
            "去重提示": [f"{v:.0f}" for v in s.llm_calls_unique_mean],
            "测试净纠正": [fmt(a, b, 1) for a, b in
                      zip(s.test_net_corrections_mean, s.test_net_corrections_sd)],
            "训练标签净纠正": [fmt(a, b, 1) for a, b in
                        zip(s.train_net_corrections_mean, s.train_net_corrections_sd)],
        })
        text += [md(show), ""]

        if "AB" not in methods:
            continue
        for metric in ["macro_f1", "accuracy", "desc_macro_f1", "ece"]:
            table = g.pivot(index="seed", columns="method", values=metric)
            primary = []
            for h, base in PRIMARY:
                if base in table:
                    primary.append({"dataset": ds, "llm": llm, "metric": metric, "family": h,
                                    **compare(table, "AB", base)})
            is_primary = ds == "d1" and llm == "qwen3" and metric == "macro_f1"
            if is_primary:
                for r, p in zip(primary, holm([r["p_raw"] for r in primary])):
                    r["p_holm"] = p
            tests += primary
            for base in ABLATIONS + ["Cascade", "FreeAL-C", "SUP"]:
                if base in table:
                    tests.append({"dataset": ds, "llm": llm, "metric": metric,
                                  "family": "ablation" if base in ABLATIONS else "other",
                                  **compare(table, "AB", base)})
        t = pd.DataFrame([r for r in tests if r["dataset"] == ds and r["llm"] == llm
                          and r["metric"] == "macro_f1"])

        def show_tests(sub, holm_col):
            cols = {"对比": [f"{r.family}: AB − {r.b}" if r.family.startswith("H") else f"AB − {r.b}"
                           for r in sub.itertuples()],
                    "差值": [f"{v:+.4f}" for v in sub.mean_diff],
                    "bootstrap 95% CI": [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(sub.ci_low, sub.ci_high)],
                    "AB 较好种子": [f"{a}/{n}" for a, n in zip(sub.seeds_a_better, sub.n_seeds)],
                    "原始 p": [f"{v:.4f}" for v in sub.p_raw]}
            if holm_col:
                cols["Holm p"] = [f"{v:.4f}" for v in sub.p_holm]
            return md(pd.DataFrame(cols))

        is_main = ds == "d1" and llm == "qwen3"
        title = "主要假设 H1–H3（预注册，Holm 校正）" if is_main else "AB 对基线（次要分析，不作显著性宣称）"
        text += [f"### {title}", "", show_tests(t[t.family.str.startswith("H")], is_main), ""]
        text += ["### 消融差值 Macro-F1（次要；正值 = 完整 AB 更好）", "",
                 show_tests(t[t.family == "ablation"], False), "",
                 "### 其他对比（次要）", "", show_tests(t[t.family == "other"], False), ""]

        fig, ax = plt.subplots(figsize=(8, 5.5))
        y = np.arange(len(s))[::-1]
        ax.barh(y, s.macro_f1_mean, xerr=s.macro_f1_sd.fillna(0), capsize=2,
                color=["#d55e00" if m == "AB" else "#999999" if m == "SUP" else "#0072b2" for m in s.method])
        ax.set_yticks(y, s.method)
        ax.set_xlabel("test Macro-F1 (mean ± SD over seeds)")
        ax.set_title(f"{ds.upper()} / {llm}")
        ax.set_xlim(0, 1)
        fig.tight_layout()
        fig.savefig(out / f"fig_macro_f1_{ds}_{llm}.png", dpi=160)
        plt.close(fig)

        ab = t[t.family == "ablation"]
        if len(ab):
            fig, ax = plt.subplots(figsize=(7, 3.8))
            y = np.arange(len(ab))[::-1]
            ax.errorbar(ab.mean_diff, y, xerr=[ab.mean_diff - ab.ci_low, ab.ci_high - ab.mean_diff],
                        fmt="o", color="#0072b2", capsize=3)
            ax.axvline(0, color="#666666", lw=1)
            ax.set_yticks(y, ["AB - " + b for b in ab.b])
            ax.set_xlabel("Macro-F1 difference (bootstrap 95% CI)")
            ax.set_title(f"{ds.upper()} / {llm}: ablations")
            fig.tight_layout()
            fig.savefig(out / f"fig_ablation_{ds}_{llm}.png", dpi=160)
            plt.close(fig)
        text += [f"![](fig_macro_f1_{ds}_{llm}.png)", "", f"![](fig_ablation_{ds}_{llm}.png)", ""]

    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "tests.csv", index=False)
    protocol = (ROOT / "PROTOCOL.md").read_text(encoding="utf8")
    text += ["## 偏差记录（摘自 PROTOCOL.md 第 7 节）", "", protocol.split("## 7. 偏差记录")[1].strip(), ""]
    (out / "RESULTS.md").write_text("\n".join(text), encoding="utf8")
    print(f"wrote {out / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
