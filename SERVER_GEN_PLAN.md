# 实验方案：服务器用大模型生成训练数据（V1，2026-12-28，写于任何相关运行之前；冻结后不改）

来自 VALIDATION_PLAN_DRAFT.md 的 V1，用户于 2026-12-28 同意定稿并运行，只用合成数据，不下载新模型。
写于看过 PARTIAL 全部成绩之后：FED-S 在 lt_p1/lt_p2 上的成绩（0.314）已知，判定表是用过的。所以这是稳健性检查，不是独立确认，论文须写明。SYN-CLS 从未运行过，未试过任何生成提示。

## 问题
只有 20% 客户端有大模型时，联邦训练（FED-S）是否好过“服务器用大模型按类别名生成示例，训练同一小模型后下发，完全不用客户端数据”（SYN-CLS）？

## 与草案的不同（均写于运行前，前三项都偏向加强对照 SYN-CLS）
1. 每类 100 条改为最多 200 条；生成种子 3 个改为 5 个（与 5 次重复一一对应）。
2. 只此一版提示改为两版，在 lt_dev 上选一版。理由：PARTIAL 的旧示例多为泛泛描述，不像账单，只用它会让对照过弱。
3. 网格 8 组改为 20 组（多于 FED-S 的 8 组），加 5 轮一档。
4. 草案的“以 SYN-CLS 作初始模型再做 FED-S”改为两模型概率平均（FUSE），不需另训练；仍只作描述，不能替代判定。

## SYN-CLS
- **生成**：qwen3，非思考模式，采样 temperature 0.8、top_p 0.95、top_k 0，每次最多 768 新 token。每（提示, 重复 r）对 16 个类别名各调用 10 次；每次 16 类为一批，`torch.manual_seed(8000 + 1000·提示号 + 100·r + 调用号)`，提示号 G1=0、G2=1，调用号 0–9。显存不足时才把该批拆成两半，并记入日志。不使用也不写入旧的大模型缓存。
- **提示 G1（泛泛，同 PARTIAL）**：`List 30 different example bank transaction descriptions for the category "{类别名}". One per line, no numbering.`
- **提示 G2（账单式）**：`List 30 different realistic raw bank statement lines for the category "{类别名}". Start each line with [debit] or [credit]. Use many different real merchant or payer names, and vary the style as real statements do: capital letters, store numbers, reference codes, cities, payment processor prefixes. One per line, no numbering.`
- G2 的格式说明来自看过 lt_dev 的描述样式（`[debit]`/`[credit]` 前缀等），相当于假设服务器知道应用的数据格式；不含任何具体交易、商户名或类别统计。
- **清理**：按行切分，去首尾空白，去行首编号或项目符号（正则 `^(?:\d+[.)]|[-*•])\s+`），去空行；若输出未以结束符收尾，丢弃最后一行。每类依调用顺序合并，按小写去重，取前 200 条；不足则全用。同一文字出现在多个类别时保留，不处理。任何类少于 30 条则停止并报告，不改提示。
- 真实标签与任何交易不进入生成或训练。
- **训练**：全部生成数据作为一个客户端（编号 0），用与 CEN-S 相同的 `fed_on`（epochs=5、batch=32，同一小模型与特征）；初始化种子 = 7600 + r。lt_dev 用 16 类，判定表用其 14 类。模型不依赖折，所以每个重复 r 用一个模型预测全表。

## 选设置（只在 lt_dev 全表，按 5 个重复的平均 Macro-F1）
提示 {G1, G2} × lr {1e-3, 3e-3} × 轮数 {5, 20, 50, 100, 200} = 20 组。并列取轮数少者，再取 lr 小者，再取 G1。
对每个提示分别选最佳设置；其中较好的提示即 SYN-CLS，另一提示也在判定表上报告（SYN-G1/SYN-G2）。
写入 `selected.json`，连同本方案、脚本、`src/`、判定表、生成数据、所用 PARTIAL 预测文件的哈希一起冻结。冻结前不得在 lt_p1/lt_p2 上运行 SYN。判定只跑一次。

## 判定
FED-S 直接用 `results_partial/preds` 里已存的 m=4 预测，不重训。重复 r 与 SYN 的重复 r 配对。
指标、按商户组重抽样的 95% CI（10000 次，种子 7500）、商户组交换置换检验（种子 7501）、对重复再抽样的敏感性 CI，都与 PARTIAL_PLAN.md 相同。只有一项检验，不需 Holm。
- **V1：FED-S@4 − SYN-CLS**。“过”须全部满足：平均差 ≥ +0.02、CI 下限 > 0、p < 0.05、两表差都 > 0、10 个 表×重复 至少 8 个 > 0。

**结论规则**
- 过：可说在合成数据上，20% 客户端有大模型时，联邦训练也好过服务器生成数据的做法。
- 不过，且 CI 上限 < 0：须写明服务器生成数据更好，在此设定下联邦训练没有必要。
- 不过的其他情形：须写明没有证据显示联邦训练优于服务器生成数据，不得说联邦训练必要。
- 不论哪种结果，都不重跑、不换提示/种子/比例、不加模块；PARTIAL 的 H1–H3 结论原文保留，并与本结果一起写。

## 只作描述
- FUSE = FED-S@4 与 SYN-CLS 概率的算术平均（同一 r）：FUSE − SYN-CLS、FUSE − FED-S@4。即使为正也只是事先写明的描述，不能替代 V1；若要据此立论，须另写方案并用新数据。
- SYN-CLS − EMB-ZS；SYN-CLS − LOCAL-S@4；FED-S 于 m=20/10/2 − SYN-CLS。均报告 CI，不检验。
- FED-S@4、SYN-CLS、FUSE 的 Accuracy、已覆盖/未覆盖类召回率、U 客户端视角（定义同 PARTIAL_PLAN.md）。
- 生成数据：每类条数、去重前后数量、与 lt_p1/lt_p2 描述完全相同（小写）的条数（事后计数，不据此删改）。
- 成本：服务器调用次数；每客户端下载一次模型约 0.80 MB。

## 实现与检查
- 新脚本 `scripts/server_gen.py`、`scripts/server_gen_report.py`，新测试 `tests/test_server_gen.py`，输出 `results_server_gen/`。复用 `partial.py` 的函数，不改 `src/`、旧脚本、旧结果。
- 测试须包括：生成与训练路径拿不到任何交易或真实标签；清理与去重规则；种子公式不重复；选设置的并列规则；冻结前不得运行判定表；FED-S 载入结果与 PARTIAL 的 summary.csv 一致。
- 另写独立脚本重算。

## 局限
- 判定表已用过，且与 lt_dev 同一合成来源。
- 该合成数据多为知名美国商户，qwen3 很可能认识，因此对 SYN-CLS 有利；在本地小商户为主的真实数据上未必如此，本实验不能回答。
- 5 组生成数据在两张表上共用，两表的 SYN 结果不完全独立。
- 只有一个大模型；生成质量受其限制，更大的服务器模型可能更强。

## 偏差记录
（空；冻结后只能在此追加）
