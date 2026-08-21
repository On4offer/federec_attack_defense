# Popular Item Count (N) 实验脚本

## 实验目的

测试不同Popular Item Count (N)值对防御性能的影响，生成论文表格数据。

## 实验配置

- **防御方法**: Ours (固定)
- **攻击方法**: A-hum, A-ra, FedRecAttack, PIECKUEA, PipAttackEB
- **数据集**: ML-100K, AZ, EP
- **N值**: 5, 10, 50, 250
- **评估指标**: 
  - ER@10 (Exposure Rate@10) - 攻击效果
  - HR@10 (Hit Rate@10) - 推荐质量

## 实验数量

```
5个攻击方法 × 3个数据集 × 4个N值 × 1个种子 = 60个实验
```

## 使用方法

### 方法1: PyCharm运行
1. 在PyCharm中打开项目
2. 右键点击 `run_popular_items_experiments.py`
3. 选择 "Run 'run_popular_items_experiments'"

### 方法2: 命令行运行
```bash
cd experiments/popular_items_N
python run_popular_items_experiments.py
```

## 输出文件

所有结果保存在 `experiments/popular_items_N/results/` 目录下：

1. **popular_items_summary_*.csv**
   - 汇总数据（按Dataset, N, Attack分组）
   - 包含平均值和标准差

2. **popular_items_all_data_*.json**
   - 完整的原始数据（包含所有epoch）
   - JSON格式，便于程序读取

3. **popular_items_summary_*.txt**
   - 人类可读的汇总报告
   - 包含实验配置和结果统计

4. **popular_items_all_epochs_*.csv**
   - 所有epoch的详细数据
   - 可用于绘制训练曲线

5. **popular_items_latex_table_*.tex**
   - 直接可用的LaTeX表格代码
   - 符合论文格式要求

## 控制台输出

脚本会实时显示：
- 当前运行的实验配置
- 每个epoch的训练输出
- 实时解析的ER@10和HR@10值
- 实验完成后的摘要信息
- 进度统计

## 注意事项

1. **运行时间**: 每个实验约0.5-1小时，总共约30-60小时
2. **数据保存**: 每个实验完成后立即保存，防止数据丢失
3. **中断恢复**: 如果中断，可以修改脚本跳过已完成的实验
4. **随机种子**: 默认使用1个种子，可在脚本中修改`SEEDS`列表增加更多种子

## 修改配置

编辑 `run_popular_items_experiments.py` 文件中的配置部分：

```python
# 修改随机种子
SEEDS = [20220110, 20220111, 20220112]  # 增加更多种子

# 修改N值
N_VALUES = [5, 10, 50, 100, 250]  # 添加更多N值

# 修改数据集
DATASETS = ['ML-100K', 'AZ', 'EP']  # 添加或删除数据集
```

## 结果使用

### 填充LaTeX表格
直接复制 `popular_items_latex_table_*.tex` 文件内容到你的LaTeX文档。

### 数据分析
使用 `popular_items_all_epochs_*.csv` 可以：
- 绘制不同N值下的训练曲线
- 分析ER@10和HR@10随epoch的变化
- 比较不同攻击方法的效果

### 统计分析
使用 `popular_items_summary_*.csv` 可以：
- 查看平均值和标准差
- 进行进一步的统计分析
- 导入Excel或其他工具

