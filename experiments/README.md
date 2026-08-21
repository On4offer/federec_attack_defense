# 实验脚本目录

这个目录包含自动化实验脚本和实验结果。

## 文件说明

- `run_benign_experiments.py` - 自动化批量运行无攻击条件下的防御方法实验脚本
- `results/` - 实验结果保存目录（自动创建）

## 使用方法

### 在PyCharm中运行

1. 右键点击 `experiments/run_benign_experiments.py`
2. 选择 **"Run 'run_benign_experiments'"**
3. 等待实验完成

### 命令行运行

```bash
python experiments/run_benign_experiments.py
```

## 输出文件

实验结果会保存在 `experiments/results/` 目录下：

1. **`benign_results_*.csv`** - 汇总数据（最后一个epoch的平均值）
2. **`benign_all_epochs_*.csv`** - 所有epoch的详细数据（包含epoch编号）
3. **`benign_results_*.json`** - 完整数据（包含所有epoch的原始数据）
4. **`benign_summary_*.txt`** - 人类可读的汇总和LaTeX表格代码

## 配置修改

编辑 `run_benign_experiments.py` 文件可以修改：

- **防御方法列表**：`DEFENSE_METHODS`
- **数据集**：`DATASETS`
- **随机种子**：`SEEDS`

## 注意事项

- 脚本会自动在 `DL_FRS/` 目录下运行 `main.py`
- 结果保存在 `experiments/results/` 目录
- 每5个实验自动保存一次，防止中断丢失数据

