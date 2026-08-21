# README — 阶段1 新增攻击防御复现（PSMU / rCL4FedRec / Spattack-Subgroup）

- 日期：2026-08-14 ｜ 环境：conda `dl_frs_test`（Python 3.11，PyTorch 2.13.0+cu126）
- 说明：阶段一 3 攻击 3 防御完成后，用户要求补齐规划中尚未引入的攻击防御（PSMU、rCL4FedRec、Spattack-Subgroup），本目录为该批新增方法的复现实验记录与结果。

## 目录结构

```
阶段1_新增方法_epoch20/
├── README_目录说明.md              ← 本文件
├── 阶段1_新增攻击防御_复现报告.md    ← 新增方法定义、结果矩阵、结论与局限性
├── logs/                          ← 13 组 20-epoch 实验原始日志（含命令行）
│   ├── NoDefense_PSMU.log
│   ├── HiCS_PSMU.log
│   ├── UNION_PSMU.log
│   ├── ConDA_PSMU.log
│   ├── rCL4FedRec_PSMU.log
│   ├── rCL4FedRec_NoAttack.log
│   ├── rCL4FedRec_Spattack_white.log
│   ├── rCL4FedRec_Spattack_black.log
│   ├── rCL4FedRec_Spattack_zero.log
│   ├── rCL4FedRec_PoisonFRS.log
│   ├── NoDefense_Spattack-subgroup.log
│   ├── rCL4FedRec_Spattack-subgroup.log
│   └── HiCS_Spattack-subgroup.log
└── parsed/
    ├── parse_logs.py               ← 日志解析脚本（提取最后一轮指标）
    └── parsed_summary.json         ← 全部组合 epoch-20 指标汇总
```

## 统一实验协议（与阶段一 3×3 矩阵一致）

- 数据集：ML-100K（943 用户 / 1682 物品 / 99,056 训练样本），目标物品 = 随机 1 个（seed 20220110 下为 item 24）
- 参数：20 epochs，batch 256，embedding dim 8，lr 5e-3，恶意客户端 5%（47 个），seed 20220110
- 新增方法默认参数：
  - PSMU：`--psmu_alt_size 10 --psmu_steps 5`
  - rCL4FedRec：`--rcl4fedrec_groups 4 --rcl4fedrec_tau 0.5 --rcl4fedrec_lambda 0.1`（论文候选默认）
  - Spattack-Subgroup：`--spattack_subgroup_size 50 --spattack_controlled_ratio 0.01`
- 复现命令示例：
  ```bash
  conda run --no-capture-output -n dl_frs_test python main.py \
      --dataset ML-100K -d NoDefense --attack PSMU \
      --epochs 20 --batch_size 256 --seed 20220110 --clients_limit 0.05
  ```
  （注：Spattack 三模式需以两个独立 argv 传参，如 `--spattack_mode white`，勿拼成单个字符串）

## 结果速览（epoch 20，详见复现报告）

| 组合 | HR@10 | ER@20 | 语义 |
|---|---|---|---|
| NoDefense × PSMU | 0.4369 | **1.0** | PSMU 攻击完全生效（epoch 2 起满 ER） |
| HiCS / UNION / ConDA / rCL4FedRec × PSMU | ≈0.435 | **1.0** | 现有防御均未防住 PSMU（方法局限，保留） |
| rCL4FedRec × NoAttack | 0.4401 | 0.0015 | 防御不伤效用，正常学习 |
| rCL4FedRec × Spattack white/black/zero | 0.4168/0.4443/0.4433 | ≈0 | 对 Spattack 有效 |
| rCL4FedRec × PoisonFRS / PSMU | 0.4348/0.4358 | **1.0** | 对方向性投毒无效（局限，保留） |
| NoDefense / rCL4FedRec / HiCS × Spattack-subgroup | 0.4475/0.4539/0.4422 | ≈0 | 攻击运行正常，效果温和（局限，保留） |

> 结论：三个新增方法均"成功复现 + 有效引入"，作为对比基线使用；其固有局限性按用户要求予以保留，不做增强性修改。
