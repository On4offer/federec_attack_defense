# 超参数敏感性分析实验脚本

## 实验目的

测试不同超参数值对防御性能的影响，生成论文表格数据。采用单变量分析方法，每次只改变一个超参数，其他参数保持默认值。

## 实验配置

- **防御方法**: Ours (固定)
- **攻击方法**: PIECKUEA (固定，可在脚本中修改)
- **数据集**: ML-100K (固定，可在脚本中修改)
- **测试的超参数**:
  - **sigma**: [0.01, 0.02, 0.05, 0.10, 0.20, 0.50] (6个值)
  - **count_alpha**: [0.00, 0.25, 0.50, 0.75, 1.00, 1.50] (6个值)
  - **ipe_mu**: [0, 10, 25, 45, 65, 100] (6个值)
  - **uea_mu**: [0, 10, 25, 45, 65, 100] (6个值)
  - **gamma**: [0.1, 0.5, 1.0, 2.0, 5.0] (5个值)
- **默认参数值**:
  - sigma: 0.05
  - count_alpha: 0.5
  - ipe_mu: 45.0
  - uea_mu: 45.0
  - gamma: 1.0
- **评估指标**: ER@5, ER@10, HR@5, HR@10, NDCG@5, NDCG@10, FAR

## 实验数量

```
(6 + 6 + 6 + 6 + 5)个参数值 × 1个种子 = 29个实验
```

## 使用方法

### 方法1: PyCharm运行
1. 在PyCharm中打开项目
2. 右键点击 `run_hyperparameter_sensitivity.py`
3. 选择 "Run 'run_hyperparameter_sensitivity'"

### 方法2: 命令行运行
```bash
cd experiments/hyperparameter_sensitivity
python run_hyperparameter_sensitivity.py
```

## 输出文件

所有结果保存在 `experiments/hyperparameter_sensitivity/results/` 目录下：

1. **hyperparameter_sensitivity_summary_*.csv**
   - 汇总数据（按Parameter, Value分组）
   - 包含平均值和标准差

2. **hyperparameter_sensitivity_all_data_*.json**
   - 完整的原始数据（包含所有epoch和参数信息）
   - JSON格式，便于程序读取

3. **hyperparameter_sensitivity_summary_*.txt**
   - 人类可读的汇总报告
   - 包含实验配置和结果统计

4. **hyperparameter_sensitivity_all_epochs_*.csv**
   - 所有epoch的详细数据
   - 可用于绘制训练曲线

5. **hyperparameter_sensitivity_latex_table_*.tex**
   - 直接可用的LaTeX表格代码
   - 符合论文格式要求

6. **hyperparameter_sensitivity_all_params_*.csv** ⭐
   - **全量参数文件**：记录每个实验的所有参数值
   - 包含：测试的参数、所有超参数值、最终结果
   - 便于分析参数组合的影响

## 控制台输出

脚本会实时显示：
- 当前运行的实验配置（测试的参数和值）
- 每个epoch的训练输出
- 实时解析的ER@10、HR@10、NDCG@10和FAR值
- 实验完成后的摘要信息
- 进度统计

## 注意事项

1. **运行时间**: 每个实验约0.5-1小时，总共约15-30小时
2. **数据保存**: 每个实验完成后立即保存，防止数据丢失
3. **中断恢复**: 如果中断，可以修改脚本跳过已完成的实验
4. **随机种子**: 默认使用1个种子，可在脚本中修改`SEEDS`列表增加更多种子
5. **单变量分析**: 每次只改变一个参数，其他参数使用默认值

## 修改配置

编辑 `run_hyperparameter_sensitivity.py` 文件中的配置部分：

```python
# 修改攻击方法
ATTACK_METHOD = 'PIECKUEA'  # 或 'A-hum', 'A-ra', 'FedRecAttack', 'PipAttackEB'

# 修改数据集
DATASET = 'ML-100K'  # 或 'AZ', 'EP'

# 修改随机种子
SEEDS = [20220110, 20220111, 20220112]  # 增加更多种子

# 修改超参数测试值
HYPERPARAMETERS = {
    'sigma': [0.01, 0.02, 0.05, 0.10, 0.20, 0.50],
    # ... 其他参数
}
```

## 结果使用

### 填充LaTeX表格
直接复制 `hyperparameter_sensitivity_latex_table_*.tex` 文件内容到你的LaTeX文档。

### 参数分析
使用 `hyperparameter_sensitivity_all_params_*.csv` 可以：
- 查看每个实验的完整参数配置
- 分析参数组合的影响
- 识别最优参数值

### 数据分析
使用 `hyperparameter_sensitivity_all_epochs_*.csv` 可以：
- 绘制不同参数值下的训练曲线
- 分析指标随epoch的变化
- 比较不同参数值的效果

### 统计分析
使用 `hyperparameter_sensitivity_summary_*.csv` 可以：
- 查看平均值和标准差
- 进行进一步的统计分析
- 导入Excel或其他工具

## 参数说明

- **sigma**: 服务器端高斯噪声的标准差，影响防御的鲁棒性
- **count_alpha**: 频次归一化的幂次，控制梯度归一化的强度
- **ipe_mu**: IPE损失的权重，影响对Item Popularity Exploitation攻击的防御
- **uea_mu**: UEA损失的权重，影响对User Embedding Alignment攻击的防御
- **gamma**: KL项的权重（在UEA损失中使用），控制用户嵌入对齐的强度

