# 恶意用户比例ρ实验

本实验用于测试不同恶意用户比例ρ（clients_limit参数）对防御性能和推荐质量的影响。

## 实验配置

- **防御方法**: 所有防御方法（NoDefense, NormBound, Bulyan, TrimmedMean, Krum, MultiKrum, Median, Regula, Ours）
- **攻击方法**: 所有攻击方法（A-hum, A-ra, FedRecAttack, PIECKUEA, PipAttack）
- **数据集**: ML-100K, AZ, EP
- **恶意用户比例ρ**: 0.01, 0.10, 0.15, 0.50
  - 注意：0.05（默认值）已经有数据了，所以不包含在此实验中
- **评估指标**: 
  - ER@K（攻击效果）：Exposure Rate@K，目标物品的曝光率
  - HR@K（推荐质量）：Hit Rate@K，推荐系统的命中率

## 使用方法

### 一键运行（推荐）

**在PyCharm中运行**：
- 右键点击 `run_malicious_ratio_experiments.py`
- 选择 "Run 'run_malicious_ratio_experiments'"

**命令行运行**：
```bash
python experiments/malicious_ratio_rho/run_malicious_ratio_experiments.py
```

### 多进程加速

脚本**自动启用多进程加速**，默认使用 `CPU核心数 - 1` 个进程并行运行。

**配置并发数**：
- 在脚本中修改 `MAX_WORKERS` 变量：
  - `None`：自动使用 CPU核心数 - 1（推荐）
  - 数字（如 `4`）：使用指定数量的进程
  - 建议：如果有GPU，设置为GPU数量；如果只有CPU，设置为CPU核心数的一半到全部

**性能说明**：
- 540个实验（9防御 × 5攻击 × 3数据集 × 4ρ值）
- 单进程：预计 ~270-540 小时
- 多进程（8核）：预计 ~34-68 小时
- 多进程（16核）：预计 ~17-34 小时

**注意事项**：
- 多进程会占用更多CPU和内存资源
- 如果系统卡顿，可以减少 `MAX_WORKERS` 的值
- 脚本会自动保存进度，即使中断也不会丢失已完成的数据
- 每完成10个实验会自动保存一次结果

## 输出文件

实验结果会保存在 `experiments/malicious_ratio_rho/results/` 目录下，包括：

1. **malicious_ratio_summary_[timestamp].csv**: 汇总结果（按数据集和ρ值分组）
2. **malicious_ratio_all_data_[timestamp].json**: 所有实验的详细数据（JSON格式）
3. **malicious_ratio_summary_[timestamp].txt**: 人类可读的汇总文本
4. **malicious_ratio_all_epochs_[timestamp].csv**: 所有epoch的详细数据
5. **malicious_ratio_latex_table_[timestamp].tex**: LaTeX表格格式（可直接用于论文）

## 实验参数说明

- `--clients_limit`: 恶意用户比例ρ，控制恶意客户端占总客户端的比例
- 其他参数使用默认值（参考 `DL_FRS/parse.py`）

## 注意事项

- 实验会自动保存每个实验的结果，即使中途中断也不会丢失已完成的数据
- 每个实验完成后会立即保存，可以随时查看进度
- 如果某个实验失败，会在最终汇总中列出失败的实验配置

