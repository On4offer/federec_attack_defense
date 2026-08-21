# 实验记录_20260814 — 目录索引

> 阶段一（3 攻击 × 3 防御复现整合）实验记录，2026-08-14。
> 本目录结构于 2026-08-14 重组，以消除命名歧义（编号双重含义、多套日志命名体系并存、废弃数据混放）。

## 目录结构

```
实验记录_20260814/
├── 阶段1_报告文档/                 # 阶段一分析报告（4 份，与日志编号不再混用）
│   ├── 阶段1_整合报告.md           # ★ 阶段一最终整合报告（原 04_阶段一整合报告.md）
│   ├── 阶段1_修复后验证分析.md      # 修复后 10 组验证分析（原 03）
│   ├── 阶段1_指标正确性分析.md      # 指标正确性分析（原 02）
│   └── 阶段1_实验指标数据汇总.md    # 早期实验数据汇总（原 01）
├── 阶段1_新增方法_epoch20/         # ★ 补充批次：PSMU / rCL4FedRec / Spattack-Subgroup（13 组，20 epochs）
│   ├── README_目录说明.md          # 本子目录索引 + 结果速览
│   ├── 阶段1_新增攻击防御_复现报告.md # ★ 新增方法定义、结果矩阵、结论与局限性
│   ├── logs/                       # 13 组统一命名 <防御>_<攻击>.log（含命令行）
│   └── parsed/                     # parse_logs.py + parsed_summary.json（epoch-20 指标）
├── 阶段1_最终数据_epoch20/         # ★ 阶段一结论所依据的最终有效数据（20 组，20 epochs）
│   ├── logs/                       # 统一命名 <攻击>_<防御>.log
│   │   ├── NoAttack_NoDefense.log ~ NoAttack_ConDA.log
│   │   ├── Spattack_white/black/zero_{NoDefense,HiCS,UNION,ConDA}.log
│   │   └── PoisonFRS_{NoDefense,HiCS,UNION,ConDA}.log
│   └── parsed/                     # 解析结果
│       ├── verify20_NoDefense_HiCS_parsed.json      # 源 verify20_parsed.json
│       ├── verify20b_UNION_ConDA_parsed.json        # 源 verify20b_parsed.json
│       ├── matrix_run_verify20.log
│       └── matrix_run_verify20b.log
└── 归档_中间数据/                  # 非最终数据（不作为结论依据）
    ├── 修复前_UNION_ConDA不学习/    # 修复前 20-epoch：UNION/ConDA 聚合尺度失配，不学习（HR≈0.12）
    ├── 早期verify_6组/              # verify_01~06（早期 1-epoch 冒烟）
    └── 早期5epoch实验_01-12/        # 早期 5-epoch 实验（含 Ours/detection/PIECKUEA，非阶段一范围）
```

## 数据来源说明

最终 20 组日志由两批实验构成（命名已统一为 `<攻击>_<防御>.log`）：

| 防御 | 数据来源 |
|---|---|
| NoDefense / HiCS | `verify20_*`（上一轮，未受修复影响） |
| UNION / ConDA | `verify20b_*`（本轮修复聚合尺度后重跑） |

> 修复前 UNION/ConDA 因聚合尺度失配（mean vs sum 差 n=256 倍）20-epoch 不学习（HR@10≈0.12），
> 该批 10 个日志已归档至 `归档_中间数据/修复前_UNION_ConDA不学习/`，**不得作为结论依据**。

## 阶段一结论速览（详见 阶段1_报告文档/阶段1_整合报告.md）

- 3 攻击（Spattack white/black/zero、PoisonFRS）× 3 防御（HiCS/UNION/ConDA）全部按原文忠实复现，仅作对比基线，局限性保留。
- 修复聚合尺度 + UNION 过滤信号后，各防御效用与基线持平（HR@10≈0.43~0.44）。
- UNION 是唯一防住全部 4 类攻击的防御（含 PoisonFRS，ER@20≈0）；HiCS/ConDA 不防定向投毒（ER=1.0）。
