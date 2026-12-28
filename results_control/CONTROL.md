# 对照实验结果：写备注 与 不写备注的两次调用

按 CONTROL_PLAN.md（冻结方案）。数据：lt_j1（3611 条）、lt_j2（3445 条）合成数据全表；模型 qwen3，贪心解码。
src 哈希（FROZEN 口径）`56ce583a3586e6dffcdda590480aa6d20370b129d64c2ab1a6eedf332f2e8b02` 与 results_v4/code_sha.txt 一致。

## 判定

**未通过**。不满足全部条件的主要对照：COT24（平均差 < +0.02、CI 下限 <= 0、有一表差 <= 0）。
按方案：不得称提升来自备注，方向 1 按现在的写法不成立。不换提示重跑。

## 主要指标（两表平均）

| 方法 | Macro-F1 lt_j1 | Macro-F1 lt_j2 | Macro-F1 平均 | Acc lt_j1 | Acc lt_j2 | Acc 平均 |
|---|---|---|---|---|---|---|
| ZERO | 0.4644 | 0.4717 | 0.4680 | 0.4888 | 0.3765 | 0.4326 |
| NOTE | 0.5373 | 0.5641 | 0.5507 | 0.6375 | 0.5190 | 0.5783 |
| COT24 | 0.5524 | 0.6049 | 0.5786 | 0.6162 | 0.5939 | 0.6050 |
| REWRITE | 0.4777 | 0.4939 | 0.4858 | 0.5129 | 0.4061 | 0.4595 |
| REVIEW | 0.4657 | 0.4729 | 0.4693 | 0.4904 | 0.3765 | 0.4335 |
| REORDER | 0.4927 | 0.5028 | 0.4977 | 0.5395 | 0.4093 | 0.4744 |
| COT128 | 0.6049 | 0.6565 | 0.6307 | 0.6898 | 0.6360 | 0.6629 |
| SHAM | 0.2184 | 0.2052 | 0.2118 | 0.2775 | 0.2023 | 0.2399 |

## 主要对照（差 = NOTE − 对照，Macro-F1）

95% CI：按商户组整组、每表每类内分层、配对重抽样 10000 次（种子 4200）。p：按商户组随机交换，双侧，10000 次（种子 4201）。

| 对照 | 平均差 | 95% CI | p | Holm p | lt_j1 差 | lt_j2 差 | 判定 |
|---|---|---|---|---|---|---|---|
| COT24 | -0.0279 | [-0.0413, -0.0150] | 0.0001 | 0.0004 | -0.0150 | -0.0408 | 不满足 |
| REWRITE | +0.0649 | [+0.0527, +0.0783] | 0.0001 | 0.0004 | +0.0596 | +0.0701 | 满足 |
| REVIEW | +0.0814 | [+0.0696, +0.0949] | 0.0001 | 0.0004 | +0.0716 | +0.0912 | 满足 |
| REORDER | +0.0530 | [+0.0404, +0.0661] | 0.0001 | 0.0004 | +0.0446 | +0.0613 | 满足 |

## 次要对照与参考（不参与判定，p 未做多重校正）

| 对照 | 平均差 | 95% CI | p | lt_j1 差 | lt_j2 差 |
|---|---|---|---|---|---|
| COT128 | -0.0800 | [-0.0946, -0.0667] | 0.0001 | -0.0676 | -0.0924 |
| SHAM | +0.3389 | [+0.3199, +0.3574] | 0.0001 | +0.3189 | +0.3588 |
| ZERO | +0.0826 | [+0.0708, +0.0961] | 0.0001 | +0.0729 | +0.0924 |

COT128 的平均 Macro-F1 不低于 NOTE：按方案只能说备注更省 token，不能说更准。

SHAM（错配备注）平均 Macro-F1 0.2118，NOTE 0.5507，ZERO 0.4680。方案未给“接近”定阈值，此处只列数值。

## 空输出与达到 token 上限

达到上限 = 输出重新分词后 token 数 >= 上限（24 或 128），为近似值（缓存只存去首尾空白后的文字）；最后一列用 >= 上限−1 作为较宽的估计。REVIEW、REORDER、ZERO 不生成文字。SHAM 的文字是 donor 行的 NOTE 备注。

| 表 | 方法 | 空输出率 | 达到上限 | >= 上限−1 |
|---|---|---|---|---|
| lt_j1 | NOTE | 0.00% | 3.52% | 4.32% |
| lt_j1 | COT24 | 0.00% | 0.03% | 0.03% |
| lt_j1 | REWRITE | 0.00% | 23.23% | 26.34% |
| lt_j1 | COT128 | 0.00% | 0.00% | 0.00% |
| lt_j1 | SHAM | 0.00% | 3.52% | 4.32% |
| lt_j2 | NOTE | 0.00% | 5.63% | 7.08% |
| lt_j2 | COT24 | 0.00% | 0.00% | 0.00% |
| lt_j2 | REWRITE | 0.00% | 22.41% | 24.82% |
| lt_j2 | COT128 | 0.00% | 0.03% | 0.03% |
| lt_j2 | SHAM | 0.00% | 5.63% | 7.08% |

## NOTE 与各对照的互相纠正（条数）

“NOTE 对对照错” 与 “对照对 NOTE 错”。

| 对照 | lt_j1 NOTE 对/对照错 | lt_j1 对照对/NOTE 错 | lt_j2 NOTE 对/对照错 | lt_j2 对照对/NOTE 错 |
|---|---|---|---|---|
| ZERO | 647 | 110 | 610 | 119 |
| COT24 | 389 | 312 | 264 | 522 |
| REWRITE | 568 | 118 | 511 | 122 |
| REVIEW | 644 | 113 | 611 | 120 |
| REORDER | 537 | 183 | 542 | 164 |
| COT128 | 278 | 467 | 236 | 639 |
| SHAM | 1418 | 118 | 1198 | 107 |

## 逐类 F1

### lt_j1

| 类别 | 条数 | ZERO | NOTE | COT24 | REWRITE | REVIEW | REORDER | COT128 | SHAM |
|---|---|---|---|---|---|---|---|---|---|
| Education | 124 | 0.527 | 0.664 | 0.682 | 0.594 | 0.525 | 0.553 | 0.822 | 0.140 |
| Entertainment | 161 | 0.365 | 0.438 | 0.574 | 0.411 | 0.369 | 0.429 | 0.726 | 0.196 |
| Groceries | 26 | 0.262 | 0.330 | 0.359 | 0.239 | 0.259 | 0.338 | 0.441 | 0.226 |
| Healthcare | 892 | 0.768 | 0.857 | 0.806 | 0.780 | 0.770 | 0.763 | 0.882 | 0.411 |
| Income | 20 | 0.320 | 0.296 | 0.370 | 0.385 | 0.320 | 0.320 | 0.270 | 0.154 |
| Insurance | 457 | 0.656 | 0.779 | 0.742 | 0.736 | 0.660 | 0.715 | 0.828 | 0.321 |
| Mortgage | 139 | 0.772 | 0.812 | 0.762 | 0.745 | 0.769 | 0.781 | 0.774 | 0.446 |
| Personal Care | 352 | 0.168 | 0.241 | 0.458 | 0.187 | 0.169 | 0.215 | 0.575 | 0.061 |
| Rent | 156 | 0.854 | 0.881 | 0.875 | 0.862 | 0.857 | 0.864 | 0.899 | 0.581 |
| Restaurants | 74 | 0.697 | 0.772 | 0.713 | 0.725 | 0.697 | 0.766 | 0.739 | 0.171 |
| Shopping | 44 | 0.256 | 0.239 | 0.268 | 0.202 | 0.256 | 0.227 | 0.370 | 0.108 |
| Subscription | 34 | 0.093 | 0.163 | 0.121 | 0.122 | 0.095 | 0.091 | 0.158 | 0.070 |
| Transfer | 96 | 0.187 | 0.369 | 0.366 | 0.212 | 0.187 | 0.196 | 0.390 | 0.096 |
| Transportation | 209 | 0.389 | 0.491 | 0.486 | 0.336 | 0.388 | 0.465 | 0.527 | 0.159 |
| Travel | 770 | 0.420 | 0.716 | 0.633 | 0.419 | 0.421 | 0.611 | 0.682 | 0.241 |
| Utilities | 57 | 0.696 | 0.549 | 0.622 | 0.689 | 0.710 | 0.549 | 0.596 | 0.114 |

### lt_j2

| 类别 | 条数 | ZERO | NOTE | COT24 | REWRITE | REVIEW | REORDER | COT128 | SHAM |
|---|---|---|---|---|---|---|---|---|---|
| Education | 34 | 0.274 | 0.379 | 0.567 | 0.338 | 0.270 | 0.240 | 0.675 | 0.090 |
| Entertainment | 161 | 0.278 | 0.307 | 0.507 | 0.275 | 0.279 | 0.312 | 0.659 | 0.151 |
| Groceries | 457 | 0.533 | 0.727 | 0.653 | 0.644 | 0.533 | 0.639 | 0.668 | 0.263 |
| Healthcare | 57 | 0.699 | 0.667 | 0.692 | 0.677 | 0.699 | 0.743 | 0.797 | 0.230 |
| Income | 20 | 0.308 | 0.320 | 0.296 | 0.286 | 0.308 | 0.286 | 0.256 | 0.000 |
| Insurance | 124 | 0.642 | 0.758 | 0.652 | 0.706 | 0.642 | 0.734 | 0.747 | 0.294 |
| Mortgage | 156 | 0.883 | 0.831 | 0.883 | 0.862 | 0.883 | 0.872 | 0.893 | 0.542 |
| Personal Care | 770 | 0.142 | 0.214 | 0.552 | 0.169 | 0.142 | 0.180 | 0.625 | 0.072 |
| Rent | 26 | 0.960 | 0.923 | 0.960 | 0.960 | 0.960 | 0.941 | 1.000 | 0.515 |
| Restaurants | 209 | 0.625 | 0.757 | 0.691 | 0.674 | 0.627 | 0.649 | 0.738 | 0.201 |
| Shopping | 352 | 0.350 | 0.485 | 0.545 | 0.365 | 0.350 | 0.384 | 0.627 | 0.181 |
| Subscription | 271 | 0.364 | 0.482 | 0.471 | 0.381 | 0.365 | 0.343 | 0.463 | 0.167 |
| Transfer | 96 | 0.148 | 0.302 | 0.337 | 0.159 | 0.148 | 0.155 | 0.347 | 0.125 |
| Transportation | 594 | 0.548 | 0.676 | 0.735 | 0.533 | 0.547 | 0.545 | 0.739 | 0.254 |
| Travel | 74 | 0.286 | 0.713 | 0.662 | 0.360 | 0.286 | 0.453 | 0.734 | 0.063 |
| Utilities | 44 | 0.507 | 0.484 | 0.475 | 0.514 | 0.528 | 0.566 | 0.537 | 0.137 |

## 生成样例（lt_j1，固定取第 0、n/3、2n/3 行）

### ZERO

- `[credit] CODECADEMY 721 UNIVERSITY LN ATLANTA 30301 GA USA` -> 不生成文字；预测 Education
- `[credit] Blue Sky Ventures Payroll` -> 不生成文字；预测 Income
- `[debit] BINNY'S #7191 SAN FRANCISCO` -> 不生成文字；预测 Transfer

### NOTE

- `[credit] CODECADEMY 721 UNIVERSITY LN ATLANTA 30301 GA USA` -> `CodeAcademy, payment for online course enrollment.`
- `[credit] Blue Sky Ventures Payroll` -> `Blue Sky Ventures Payroll - payment for employee salaries and benefits.`
- `[debit] BINNY'S #7191 SAN FRANCISCO` -> `BINNY'S #7191 SAN FRANCISCO - Payment to a retail store for merchandise purchase.`

### COT24

- `[credit] CODECADEMY 721 UNIVERSITY LN ATLANTA 30301 GA USA` -> `Education`
- `[credit] Blue Sky Ventures Payroll` -> `Income`
- `[debit] BINNY'S #7191 SAN FRANCISCO` -> `Shopping`

### REWRITE

- `[credit] CODECADEMY 721 UNIVERSITY LN ATLANTA 30301 GA USA` -> `Credit to CODECADEMY at 721 UNIVERSITY LN, ATLANTA, 30301, GA`
- `[credit] Blue Sky Ventures Payroll` -> `Credit to Blue Sky Ventures for Payroll.`
- `[debit] BINNY'S #7191 SAN FRANCISCO` -> `Debit to BINNY'S account #7191 in San Francisco.`

### REVIEW

- `[credit] CODECADEMY 721 UNIVERSITY LN ATLANTA 30301 GA USA` -> 不生成文字；预测 Education
- `[credit] Blue Sky Ventures Payroll` -> 不生成文字；预测 Income
- `[debit] BINNY'S #7191 SAN FRANCISCO` -> 不生成文字；预测 Transfer

### REORDER

- `[credit] CODECADEMY 721 UNIVERSITY LN ATLANTA 30301 GA USA` -> 不生成文字；预测 Education
- `[credit] Blue Sky Ventures Payroll` -> 不生成文字；预测 Income
- `[debit] BINNY'S #7191 SAN FRANCISCO` -> 不生成文字；预测 Transfer

### COT128

- `[credit] CODECADEMY 721 UNIVERSITY LN ATLANTA 30301 GA USA` -> `The transaction is categorized under Education because it involves a payment to Codecademy, an online learning platform related to education and skill development.`
- `[credit] Blue Sky Ventures Payroll` -> `The transaction [credit] Blue Sky Ventures Payroll is categorized under Income because it represents payment received for work performed, typically from an employer.`
- `[debit] BINNY'S #7191 SAN FRANCISCO` -> `The transaction involves a debit to BINNY'S in San Francisco, which is a retail store. This likely relates to a purchase made at a retail location, so it falls under the Shopping category.`

### SHAM

- `[credit] CODECADEMY 721 UNIVERSITY LN ATLANTA 30301 GA USA` -> `Choice Home Warranty - payment for home warranty services.`（donor 行 1329）
- `[credit] Blue Sky Ventures Payroll` -> `Talkspace, payment for mental health services.`（donor 行 982）
- `[debit] BINNY'S #7191 SAN FRANCISCO` -> `Kim Optometry - payment for eye care services.`（donor 行 703）

## 局限

- 之前已看过 NOTE 和 ZERO 在 lt_j1、lt_j2 上的成绩，不是盲测；新对照在这两表上此前从未运行。
- 一个模型、一个合成来源、每种对照一种措辞；结论不能推到真实数据。
- 调用次数相同，但生成 token 数不同：REVIEW、REORDER 不生成文字。
- SHAM 的排列用种子 4100 生成，违反约束的位置用同一生成器的随机交换修复。
