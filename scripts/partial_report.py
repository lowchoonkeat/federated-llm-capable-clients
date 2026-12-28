"""Metrics, tests and decision rules of PARTIAL_PLAN.md. Reads results_partial, writes
PARTIAL.md and summary.csv. Usage: python scripts/partial_report.py
"""
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import control_two_call_report as CR
import distill as X
import distill_report as R
import partial as P
from src import fl

N_RESAMPLE = 10000
BOOT_SEED, PERM_SEED = 7500, 7501
THRESHOLD, ALPHA, MIN_POSITIVE = 0.02, 0.05, 8
ENS_MARGIN = 0.01
M = P.MAIN_M
# name, A, B
HYPOTHESES = (("H1", f"FED-S@{M}", f"LOCAL-S@{M}"), ("H2", f"FED-S@{M}", "EMB-ZS"),
              ("H3", f"FED-SEMI@{M}", f"FED-S@{M}"))
TITLES = {"H1": "协作有价值", "H2": "好过不需训练、U 自己能运行的零样本分类", "H3": "无标签数据有用"}
MAIN_METHODS = (f"FED-S@{M}", f"LOCAL-S@{M}", "EMB-ZS", f"FED-SEMI@{M}")
SINGLE = ("CEN-S", "FED-MIX", "SUP-S")
LLM_METHODS = (("LLM-COT", "COT128"), ("LLM-ZERO", "ZERO"), ("LLM-SMALL", "SMALL"))
COVERAGE_METHODS = (f"FED-S@{M}", f"FED-SEMI@{M}", "EMB-ZS")
USER_METHODS = (f"FED-S@{M}", f"LOCAL-S@{M}", f"ENS-S@{M}", "EMB-ZS", f"FED-SEMI@{M}", "FED-MIX")
MODEL_MB_PER_DIM = 4 / 1e6      # float32


# ------------------------------------------------------------------ predictions
def local_probs(name, m, r, rounds, n, K):
    """(m, n, K): unit u is the u-th smallest client of S in each fold."""
    full, seen = np.full((m, n, K), np.nan), np.zeros(n, int)
    for f in range(P.N_FOLDS):
        z = np.load(P.judge_path(name, "LOCAL-S", max(P.LOCAL_MS), f, r))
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
    sel, reps = s["selected"], P.REPS

    def trained(method, m, setting):
        rounds = sel[setting]["rounds"]
        return np.stack([X.assemble([P.judge_path(name, method, m, f, r) for f in range(P.N_FOLDS)],
                                    f"probs{rounds}", n, K).argmax(-1)[None] for r in reps])

    out = {}
    for m in P.FED_MS:
        out[f"FED-S@{m}"] = trained("FED-S", m, "FED-S")
    for m in P.SEMI_MS:
        out[f"FED-SEMI@{m}"] = trained("FED-SEMI", m, "FED-SEMI")
    for m in P.LOCAL_MS:
        probs = [local_probs(name, m, r, sel["LOCAL-S"]["rounds"], n, K) for r in reps]
        out[f"LOCAL-S@{m}"] = np.stack([p.argmax(-1) for p in probs])
        out[f"ENS-S@{m}"] = np.stack([p.mean(0).argmax(-1)[None] for p in probs])
    for method, setting in zip(SINGLE, ("CEN-S", "FED-S", "FED-S")):
        out[method] = trained(method, M, setting)
    for method, key in LLM_METHODS:
        out[method] = np.tile(P.labels_of(name, key), (len(reps), 1, 1))
    z = np.load(P.OUT / "preds" / f"judge_{name}_EMB-ZS.npz")
    for v in P.EMB_VARIANTS:
        out[f"EMB-ZS-{v}"] = np.tile(z[v].argmax(1), (len(reps), 1, 1))
    out["EMB-ZS"] = out[f"EMB-ZS-{s['emb_variant']}"]
    return out


# ------------------------------------------------------------------ statistics
def f1_per_rep(y, preds, n_class):
    """preds (reps, units, n) -> (reps,) Macro-F1, mean over units."""
    return np.array([np.mean([CR.scores(y, u, n_class)[0] for u in rep]) for rep in preds])


def sensitivity(tables, preds_a, preds_b, weights, n_class, seed=BOOT_SEED):
    """Bootstrap that also resamples the repetitions with replacement, separately per table."""
    rng = np.random.default_rng([seed, 1])
    total = 0.0
    for t, (table, a, b, w) in enumerate(zip(tables, preds_a, preds_b, weights)):
        each = np.stack([R.bootstrap_diff([table], [a[r:r + 1]], [b[r:r + 1]], [w], n_class)
                         for r in range(len(a))], axis=1)              # (B, reps)
        pick = rng.integers(0, each.shape[1], each.shape)
        total = total + np.take_along_axis(each, pick, 1).mean(1)
    return total / len(tables)


class Comparer:
    def __init__(self, tables, preds, n_class):
        self.tables, self.P, self.K = tables, preds, n_class
        self.W = R.resamples(tables, N_RESAMPLE, BOOT_SEED)
        self.S = R.swaps(tables, N_RESAMPLE, PERM_SEED)

    def __call__(self, a, b, test=True):
        pa, pb = [p[a] for p in self.P], [p[b] for p in self.P]
        d = [f1_per_rep(y, x, self.K) - f1_per_rep(y, z, self.K)
             for (y, _), x, z in zip(self.tables, pa, pb)]
        per = [float(v.mean()) for v in d]
        boot = R.bootstrap_diff(self.tables, pa, pb, self.W, self.K)
        sens = sensitivity(self.tables, pa, pb, self.W, self.K)
        out = dict(diff=float(np.mean(per)), per=per, rep_table=[v.tolist() for v in d],
                   positive=int(sum((v > 0).sum() for v in d)),
                   lo=float(np.quantile(boot, .025)), hi=float(np.quantile(boot, .975)),
                   slo=float(np.quantile(sens, .025)), shi=float(np.quantile(sens, .975)))
        if test:
            out["p"] = R.permutation_p(self.tables, pa, pb, self.S, self.K)
        return out


def passes(diff, lo, holm_p, per_table, positive):
    """-> list of failed conditions (empty = passed)."""
    checks = ((f"平均差 < +{THRESHOLD}", diff >= THRESHOLD), ("CI 下限 <= 0", lo > 0),
              (f"Holm p >= {ALPHA}", holm_p < ALPHA), ("有一表差 <= 0", min(per_table) > 0),
              (f"表×重复中差 > 0 的少于 {MIN_POSITIVE} 个", positive >= MIN_POSITIVE))
    return [s for s, ok in checks if not ok]


def conclusions(ok, ens, mix, better):
    """ok: H -> bool. ens: FED-S - ENS-S; mix: FED-MIX - better (diff, lo, hi)."""
    out = []
    if ok["H1"] and ok["H2"]:
        out.append("H1、H2 都过：可说在合成数据上，20% 客户端有大模型时，其余客户端能从联邦得到更好的模型。")
    if ok["H1"]:
        if ens["diff"] < ENS_MARGIN or ens["lo"] <= 0 <= ens["hi"]:
            out.append("H1 过，但 FED-S − ENS-S 的平均差 < 0.01 或 CI 含 0：只能说合并多个客户端的知识有用，"
                       "不能说需要多轮联邦训练。")
    failed = [h for h in ("H1", "H2") if not ok[h]]
    if failed:
        out.append(f"{'、'.join(failed)} 不过（" + "；".join(f"{h} {TITLES[h]}" for h in failed)
                   + "）：此方向不成立。不换比例、种子、τ 或提示重跑，也不加模块。")
    if ok["H3"]:
        out.append("H3 过：可说无标签客户端参与训练有额外帮助。")
    else:
        out.append("H3 不过：U 只需接收模型；不得推荐 FED-SEMI。")
    if mix["diff"] > 0 and mix["lo"] > 0:
        out.append(f"FED-MIX 高于较好者 {better}（CI 下限 > 0）：让弱设备运行小模型更好。")
    else:
        out.append(f"FED-MIX 相对较好者 {better} 未达到“高于且 CI 下限 > 0”，该条规则不触发。")
    return out


# ------------------------------------------------------------------ secondary analyses
def covered_classes(y_train, parts, S, n_class):
    """(C,) bool: the training data of S holds at least one sample of the class."""
    return np.bincount(y_train[np.concatenate([parts[k] for k in S])], minlength=n_class) > 0


def recall_on(y, preds, mask):
    """Pooled recall of the rows in mask; preds (units, n), mean over units. nan if empty."""
    return float((preds[:, mask] == y[mask]).mean()) if mask.any() else np.nan


def user_values(y_test, preds, train_labels, n_class):
    """One client: recall of every class of this fold's test set (preds (units, n_test)),
    weighted by the client's true training proportions; classes without test rows are dropped
    and the weights renormalised. Mean over units; nan if no class is left."""
    support = np.bincount(y_test, minlength=n_class).astype(float)
    weight = np.bincount(train_labels, minlength=n_class) * (support > 0)
    if weight.sum() == 0:
        return np.nan
    weight = weight / weight.sum()
    values = []
    for p in preds:
        hit = np.bincount(y_test[p == y_test], minlength=n_class)
        values.append((weight * hit / np.maximum(support, 1)).sum())
    return float(np.mean(values))


def secondary(name, preds):
    """-> coverage: method -> (reps, 2) [covered, uncovered]; rows: (reps, 2) row counts;
    user: method -> list of per (U client, fold, rep) values."""
    classes, y, _, groups = P.load_table(name)
    K = len(classes)
    folds = X.make_folds(y, groups, P.FOLD_SEEDS[name])
    R_ = len(P.REPS)
    cov = {m: np.full((R_, 2), np.nan) for m in COVERAGE_METHODS}
    rows, user = np.zeros((R_, 2), int), {m: [] for m in USER_METHODS}
    for i, r in enumerate(P.REPS):
        covered_row = np.zeros(len(y), bool)
        for f in range(P.N_FOLDS):
            tr, te, parts, _ = P.split_of(y, groups, folds, f, r)
            S = P.draw_s(name, f, r, M)
            covered_row[te] = covered_classes(y[tr], parts, S, K)[y[te]]
            for k in sorted(set(range(P.N_CLIENTS)) - set(S.tolist())):
                for m in USER_METHODS:
                    user[m].append(user_values(y[te], preds[m][i][:, te], y[tr][parts[k]], K))
        rows[i] = covered_row.sum(), (~covered_row).sum()
        for m in COVERAGE_METHODS:
            cov[m][i] = recall_on(y, preds[m][i], covered_row), recall_on(y, preds[m][i], ~covered_row)
    return cov, rows, user


def pseudo_label_stats(name, s):
    """(m, round) -> [kept, total, correct], summed over folds and repetitions. Scored here,
    after training; the training code never had these labels."""
    y = P.load_table(name)[1]
    out = {}
    for m in P.SEMI_MS:
        for f in range(P.N_FOLDS):
            for r in P.REPS:
                z = np.load(P.judge_path(name, "FED-SEMI", m, f, r))
                truth = y[z["semi_row"]]
                for rnd, keep, lab in zip(z["semi_rounds"].tolist(), z["semi_keep"], z["semi_label"]):
                    acc = out.setdefault((m, rnd), np.zeros(3))
                    acc += [keep.sum(), len(keep), (lab[keep] == truth[keep]).sum()]
    return out


def model_mb(n_class):
    """Parameters of the small model and their size in MB (float32, one direction)."""
    n = sum(p.numel() for p in fl.make_model(n_class, 0).parameters())
    return n, n * MODEL_MB_PER_DIM


def costs(name, s):
    """Means over (fold, rep): LLM calls of S and U, and MB sent plus received per client."""
    classes, y, _, groups = P.load_table(name)
    mb = model_mb(len(classes))[1]
    folds = X.make_folds(y, groups, P.FOLD_SEEDS[name])
    sel, N = s["selected"], P.N_CLIENTS
    calls, traffic = {}, {}

    def add(table, key, value):
        table.setdefault(key, []).append(value)

    for f in range(P.N_FOLDS):
        for r in P.REPS:
            tr, _, parts, _ = P.split_of(y, groups, folds, f, r)
            for m in P.FED_MS:
                S = P.draw_s(name, f, r, m)
                n_s = sum(len(parts[k]) for k in S)
                add(calls, m, (2 * n_s, len(tr) - n_s))
                R_fed = sel["FED-S"]["rounds"]
                add(traffic, f"FED-S@{m}", (2 * R_fed * mb, mb if m < N else np.nan))
            for m in P.LOCAL_MS:
                add(traffic, f"LOCAL-S@{m}", (mb, mb))
                add(traffic, f"ENS-S@{m}", (mb + (m - 1) * mb, m * mb))
            for m in P.SEMI_MS:
                R_semi = sel["FED-SEMI"]["rounds"]
                z = np.load(P.judge_path(name, "FED-SEMI", m, f, r))
                ups = float((z["semi_kept"] > 0).sum(0).mean())     # uploads per U client
                down = max(R_semi - P.WARMUP, 0)
                add(traffic, f"FED-SEMI@{m}", (2 * R_semi * mb, (down + ups + 1) * mb))
    mean = lambda d: {k: np.mean(v, axis=0) for k, v in d.items()}
    return mean(calls), mean(traffic)


# ------------------------------------------------------------------ report
def md(head, rows):
    return CR.table_md(head, rows)


def ci(c, lo="lo", hi="hi"):
    return f"[{c[lo]:+.4f}, {c[hi]:+.4f}]"


def main():
    s = P.verify_frozen()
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
            f1[t, m] = f1_per_rep(y, preds[t][m], K)
            acc[t, m] = (preds[t][m] == y).mean(axis=(1, 2))
    mean_f1 = {m: float((f1[0, m].mean() + f1[1, m].mean()) / 2) for m in methods}
    mean_acc = {m: float((acc[0, m].mean() + acc[1, m].mean()) / 2) for m in methods}

    compare = Comparer(tables, preds, K)
    H = {h: compare(a, b) for h, a, b in HYPOTHESES}
    for h, v in zip(H, CR.holm([H[h]["p"] for h in H])):
        H[h]["holm"] = float(v)
    for h in H:
        c = H[h]
        c["failed"] = passes(c["diff"], c["lo"], c["holm"], c["per"], c["positive"])
    ok = {h: not H[h]["failed"] for h in H}
    better = max((f"FED-S@{M}", f"FED-SEMI@{M}"), key=lambda m: mean_f1[m])
    ens = compare(f"FED-S@{M}", f"ENS-S@{M}", test=False)
    mix = compare("FED-MIX", better, test=False)

    n_units = len(P.REPS) * len(P.JUDGE)
    L = ["# 只有部分客户端能运行大模型：结果", "",
         f"按 PARTIAL_PLAN.md（冻结方案）。只用合成数据；主大模型 qwen3。selected.json 冻结于 {s['frozen_at']}。",
         f"src 哈希 `{s['hashes']['src']}` 与 results_v4/code_sha.txt 一致。", "",
         "## 结论（按事先定下的规则）", ""]
    L += ["- " + c for c in conclusions(ok, ens, mix, better)] + [""]

    L += [f"## 判定（m={M}）", "",
          f"差 = A − B，Macro-F1（{K} 类），两表平均。95% CI 与 p：按商户组，{N_RESAMPLE} 次（种子 "
          f"{BOOT_SEED} / {PERM_SEED}）。敏感性 CI 另对重复有放回重抽样（每表分别抽）。"
          f"EMB-ZS 用开发集选中的类别文字 ({s['emb_variant']})。", ""]
    L += md(["假设", "A − B", "差", "95% CI", "敏感性 CI", "p", "Holm p", "lt_p1 差", "lt_p2 差",
             f"表×重复差>0（共 {n_units}）", "判定"],
            [[f"{h} {TITLES[h]}", f"{a} − {b}", f"{H[h]['diff']:+.4f}", ci(H[h]),
              ci(H[h], "slo", "shi"), f"{H[h]['p']:.4f}", f"{H[h]['holm']:.4f}",
              f"{H[h]['per'][0]:+.4f}", f"{H[h]['per'][1]:+.4f}", H[h]["positive"],
              "过" if ok[h] else "不过（" + "、".join(H[h]["failed"]) + "）"]
             for h, a, b in HYPOTHESES])
    L += md(["假设", "lt_p1 各重复的差", "lt_p2 各重复的差"],
            [[h] + [" / ".join(f"{v:+.4f}" for v in H[h]["rep_table"][t]) for t in (0, 1)] for h in H])

    L += ["## 附加比较（只用于结论规则，不做检验）", ""]
    L += md(["A − B", "差", "95% CI", "敏感性 CI", "lt_p1 差", "lt_p2 差"],
            [[name, f"{c['diff']:+.4f}", ci(c), ci(c, "slo", "shi"), f"{c['per'][0]:+.4f}",
              f"{c['per'][1]:+.4f}"]
             for name, c in ((f"FED-S@{M} − ENS-S@{M}", ens), (f"FED-MIX − {better}", mix))])

    L += ["## 各方法", "", "各重复平均；LOCAL-S 为 m 个单独模型的平均。@ 后为 m；CEN-S、FED-MIX、SUP-S 为 m=4。", ""]
    order = list(MAIN_METHODS) + [f"ENS-S@{M}", *SINGLE] + [f"EMB-ZS-{v}" for v in P.EMB_VARIANTS] \
        + [m for m, _ in LLM_METHODS]
    L += md(["方法", "Macro-F1 lt_p1", "Macro-F1 lt_p2", "Macro-F1 平均", "Acc lt_p1", "Acc lt_p2",
             "Acc 平均"],
            [[m] + [f"{f1[t, m].mean():.4f}" for t in (0, 1)] + [f"{mean_f1[m]:.4f}"]
             + [f"{acc[t, m].mean():.4f}" for t in (0, 1)] + [f"{mean_acc[m]:.4f}"] for m in order])

    L += ["## 曲线（只作描述）", ""]
    for title, means in (("Macro-F1", mean_f1), ("Accuracy", mean_acc)):
        L += [title + "（两表平均）", ""]
        L += md(["方法"] + [f"m={m}" for m in P.FED_MS],
                [[base] + [f"{means[f'{base}@{m}']:.4f}" if f"{base}@{m}" in means else "-"
                           for m in P.FED_MS] for base in ("FED-S", "FED-SEMI", "LOCAL-S", "ENS-S")])

    sec = [secondary(n, preds[t]) for t, n in enumerate(P.JUDGE)]
    L += [f"## 次要分析 1：覆盖（m={M}）", "",
          "已覆盖 = 该折 S 的训练数据含该类（真实标签）。合并召回率 = 这类测试行的总正确率，先按表、重复计算再平均。", ""]
    rows = []
    for m in COVERAGE_METHODS:
        vals = np.concatenate([sec[t][0][m] for t in range(2)])       # (tables * reps, 2)
        rows.append([m] + [f"{v[~np.isnan(v)].mean():.4f}" if (~np.isnan(v)).any() else "-"
                           for v in vals.T])
    L += md(["方法", "已覆盖类召回率", "未覆盖类召回率"], rows)
    L += md(["表", "各重复中已覆盖类的测试行数", "未覆盖类的测试行数"],
            [[n, " / ".join(map(str, sec[t][1][:, 0])), " / ".join(map(str, sec[t][1][:, 1]))]
             for t, n in enumerate(P.JUDGE)])

    L += [f"## 次要分析 2：U 客户端视角（m={M}）", "",
          "每个 U 客户端按自己训练数据的真实类别比例加权该折各类召回率，对 U、折、重复、表平均。", ""]
    rows = []
    for m in USER_METHODS:
        v = np.array([x for t in range(2) for x in sec[t][2][m]])
        rows.append([m, f"{v[~np.isnan(v)].mean():.4f}", int((~np.isnan(v)).sum()), int(np.isnan(v).sum())])
    L += md(["方法", "加权召回率", "计入的 (U, 折, 重复, 表)", "无可计类别而剔除"], rows)

    L += ["## 次要分析 3：FED-SEMI 伪标签（事后评分）", "",
          "保留率 = 保留条数 / U 的全部条数；正确率只算保留的条。两表、各折、各重复合并计数。", ""]
    pl = {}
    for n in P.JUDGE:
        for key, v in pseudo_label_stats(n, s).items():
            pl[key] = pl.get(key, 0) + v
    L += md(["m", "轮", "保留率", "正确率"],
            [[m, rnd, f"{v[0] / v[1]:.4f}", f"{v[2] / v[0]:.4f}" if v[0] else "-"]
             for (m, rnd), v in sorted(pl.items(), key=lambda kv: (-kv[0][0], kv[0][1]))])

    L += ["## 次要分析 4：成本", ""]
    n_par, mb = model_mb(K)
    L += [f"小模型参数 {n_par:,} 个，float32 单向 {mb:.2f} MB。qwen3 COT128 每条 2 次调用（生成 + 分类）；"
          f"qwen25 ZERO 每条 1 次。下表为每个（折, 重复）一次完整训练的平均值。", ""]
    cost = [costs(n, s) for n in P.JUDGE]
    L += md(["表", "m", "S 的 qwen3 调用", "U 的大模型调用（FED-MIX，qwen25）", "U 的大模型调用（其他方法）"],
            [[n, m, f"{cost[t][0][m][0]:.0f}", f"{cost[t][0][m][1]:.0f}" if m == M else "-", 0]
             for t, n in enumerate(P.JUDGE) for m in P.FED_MS])
    L += [f"EMB-ZS (c) 的示例由服务器每类调用 qwen3 一次（开发阶段 {len(P.load_examples())} 次，"
          f"判定表只用其中 {K} 类），设备上不调用大模型。", ""]
    traffic = {k: (cost[0][1][k] + cost[1][1][k]) / 2 for k in cost[0][1]}
    mix_mb = 2 * s["selected"]["FED-S"]["rounds"] * mb
    L += md(["方法", "每个 S 客户端 上传+下载 MB", "每个 U 客户端 上传+下载 MB"],
            [[k, f"{v[0]:.2f}", "-（无 U）" if np.isnan(v[1]) else f"{v[1]:.2f}"]
             for k, v in traffic.items()]
            + [["FED-MIX", f"{mix_mb:.2f}", f"{mix_mb:.2f}"], ["SUP-S", f"{traffic[f'FED-S@{M}'][0]:.2f}",
               f"{traffic[f'FED-S@{M}'][1]:.2f}"], ["EMB-ZS", "0", "0"]])
    L += ["全程参与的客户端按 2 × 单向大小 × 轮数计（不含最后一次下发）；只接收模型的客户端计最终模型。",
          "CEN-S 上传原始数据而不是模型（违反隐私，仅参考）。", ""]

    L += ["## 开发集上的选择（lt_dev，5 折，重复 0，m=4，Macro-F1）", ""]
    L += md(["方法", "lr", "轮数", "τ"],
            [[m, f"{v['lr']:g}", v["rounds"], v.get("tau", "")] for m, v in s["selected"].items()])
    L += [f"EMB-ZS 选中 ({s['emb_variant']})。FED-SEMI 的网格有 12 组，多于其他训练方法的 8 组。", ""]
    L += md(["方法", "lr", "τ", "轮数", "Macro-F1"],
            [[x["method"], f"{x['lr']:g}", x["tau"] or "", x["rounds"], f"{x['f1']:.4f}"]
             for x in s["dev_scores"]])
    L += md(["EMB-ZS 类别文字", "Macro-F1"],
            [[x["variant"], f"{x['f1']:.4f}"] for x in s["dev_emb_scores"]])

    L += ["## 数据", ""]
    rows = []
    for i, c in enumerate(classes):
        row = [c]
        for n in P.JUDGE:
            _, y, _, g = info[n]
            row += [int((y == i).sum()), len(set(g[y == i]))]
        rows.append(row)
    rows.append(["合计"] + [v for n in P.JUDGE for v in (len(info[n][1]), len(set(info[n][3])))])
    L += md(["类别", "lt_p1 条数", "lt_p1 组数", "lt_p2 条数", "lt_p2 组数"], rows)

    L += ["## 局限", "",
          "- 一个合成来源、一个主大模型。",
          "- 客户端与设备能力都是模拟的，且能力与数据分布无关；现实中可能相关。",
          "- 伪标签由与旧实验相同的提示产生，而该提示是在 lt_j1/lt_j2 上看到好成绩后选用的。",
          "- 模型更新仍可能泄露信息；本实验不含差分隐私或安全聚合。",
          "- FED-SEMI 只代表一种简单半监督做法；H3 不过不等于所有 FSSL 方法无效。",
          "- 未测试“服务器用大模型合成训练数据、完全不用客户端数据”的更强做法。",
          "- 结论不能推到真实数据。", ""]
    (P.OUT / "PARTIAL.md").write_text("\n".join(L), encoding="utf8")

    with open(P.OUT / "summary.csv", "w", newline="", encoding="utf8") as fh:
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
            w.writerow(["hypothesis", "mean", h, "", "", c["diff"], c["lo"], c["hi"], c["slo"],
                        c["shi"], c["p"], c["holm"], c["positive"], ok[h]])
        for name, c in ((f"FED-S@{M} - ENS-S@{M}", ens), (f"FED-MIX - {better}", mix)):
            w.writerow(["comparison", "mean", name, "", "", c["diff"], c["lo"], c["hi"], c["slo"],
                        c["shi"], "", "", c["positive"], ""])
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
