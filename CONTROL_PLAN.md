# 对照实验方案：“写备注” 与 “不写备注的两次调用”（2026-12-27，写于任何新对照运行之前）

**问题**：先写备注再分类（NOTE）比直接分类（ZERO）高约 0.08–0.11。这是备注内容的作用，还是任何两次调用都有？

## 数据与模型
- 判定：lt_j1（3611 条）、lt_j2（3445 条）**全表**，不切分、不训练（各方法都只用大模型，不需训练集）。两表商户组互斥。只用合成数据，不碰 MoneyVis 和参与者数据。
- 格式检查：只用 lt_dev 前 60 条，只看输出是否为空、截断、格式是否正确，**不算成绩、不据此改提示**；只有程序错误可以修。
- 模型 `qwen3`，贪心解码，关闭 thinking，与以往相同。`src/` 不改；`src/{data,fl,methods,llm,oracle}.py` 哈希口径与 results_v4/code_sha.txt 相同。

## 方法（L = `label_prompt(classes, X, 0, 0)`，X 为交易文字 text）
| 名称 | 调用 1 | 调用 2 | 角色 |
|---|---|---|---|
| ZERO | L(text) | 无 | 参考，1 次调用 |
| NOTE | `note_prompt(text)`，24 token | L(`text (merchant purpose: 输出)`)，即现有 `with_note` | 被检验 |
| COT24 | 推理短语，24 token | L(`text (reasoning: 输出)`) | 主要对照 |
| REWRITE | 改写成通顺文字，24 token | L(`text (plain wording: 输出)`) | 主要对照 |
| REVIEW | L(text) 取最高类 | 复核提示 | 主要对照 |
| REORDER | L(text) | L(text) 但类别倒序，两次概率按类对齐后算术平均 | 主要对照 |
| COT128 | 推理，128 token | 同 COT24 | 次要：更长的推理 |
| SHAM | 用同表另一条、不同商户组、不同文字的备注（种子 4100 的随机排列） | L(`text (merchant purpose: 错配备注)`) | 次要：检验内容是否要对 |

提示原文（冻结；输出为空时用原 text，与 `with_note` 相同；输出中的换行替换成空格）：
- COT 共用开头：`Think about which category this bank transaction belongs to.\n\nCategories: {类别名以逗号加空格连接}\n\nDescription: {text}\n\n`
  - COT24 结尾：`Give your reasoning in one short phrase. Reply with the phrase only.`
  - COT128 结尾：`Reason step by step in at most three short sentences. Reply with the reasoning only.`
- REWRITE：`Rewrite this bank transaction description as plain, readable words. Expand abbreviations but do not add any other information. Reply with the rewritten description only.\n\nDescription: {text}`
- REVIEW 第二次：在 L(text) 末句 `Reply with only the letter of the category.` 之前插入 `A first pass chose: {字母}. {类别名}\nCheck whether this is correct and choose the best category.\n\n`。

不调任何提示。这些措辞未经比较挑选；NOTE 的措辞也自第一版起未改。

## 指标与统计
- 每表算 Macro-F1（16 类），两表取平均为主要指标；另报 Accuracy。
- 差值 = NOTE − 对照。95% CI：按商户组整组重抽样，在每表每类内分层，配对，10000 次，种子 4200。
- p 值：以商户组为单位随机交换两方法的预测，双侧，10000 次，(b+1)/(m+1)，种子 4201。4 个主要对照做 Holm。

## 判定（事先定下）
**“备注内容有独立作用” 须对 COT24、REWRITE、REVIEW、REORDER 四者全部满足**：平均差 ≥ +0.02、CI 下限 > 0、Holm p < 0.05，且两表各自的差 > 0。
- 全部满足：可继续方向 1。
- 任一不满足：写明是哪一个；不得称提升来自备注，方向 1 按现在的写法不成立。不换提示重跑。
- COT128 不参与判定；若它不低于 NOTE，只能说备注更省 token，不能说更准。SHAM 若接近 NOTE，则说明内容不重要。

## 局限
- 之前已看过 NOTE 和 ZERO 在 lt_j1、lt_j2 上的成绩，不是盲测；新对照在这两表上从未运行。
- 一个模型、一个合成来源、每种对照一种措辞；结论不能推到真实数据。
- 调用次数相同，但生成 token 数不同：REVIEW、REORDER 不生成文字。
