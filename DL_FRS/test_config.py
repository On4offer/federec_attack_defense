"""
快速测试脚本 - 验证配置是否正确
运行此脚本可以快速检查：
1. 数据集是否存在
2. 参数解析是否正常
3. 导入是否成功
"""
import sys
from pathlib import Path

print("="*80)
print("Configuration Test")
print("="*80)

# 检查数据集
print("\n1. Checking datasets...")
data_dir = Path('DL_FRS/Data')
if data_dir.exists():
    datasets = ['ML-100K', 'AZ', 'EP']
    for dataset in datasets:
        dataset_path = data_dir / dataset
        if dataset_path.exists():
            print(f"   ✓ {dataset} exists")
        else:
            print(f"   ✗ {dataset} NOT FOUND at {dataset_path}")
else:
    print(f"   ✗ Data directory not found at {data_dir}")

# 检查导入
print("\n2. Checking imports...")
try:
    from parse import args
    print("   ✓ parse.py imported successfully")
    print(f"   ✓ Default defense: {args.defense}")
    print(f"   ✓ Default dataset: {args.dataset}")
    print(f"   ✓ Default seed: {args.seed}")
except Exception as e:
    print(f"   ✗ Failed to import parse.py: {e}")

try:
    import main
    print("   ✓ main.py imported successfully")
except Exception as e:
    print(f"   ✗ Failed to import main.py: {e}")

# 检查实验脚本
print("\n3. Checking experiment script...")
exp_script = Path('experiments/run_benign_experiments.py')
if exp_script.exists():
    print(f"   ✓ Experiment script exists: {exp_script}")
else:
    print(f"   ✗ Experiment script not found: {exp_script}")

print("\n" + "="*80)
print("Test completed!")
print("="*80)
print("\nIf all checks passed, you can run:")
print("  python experiments/run_benign_experiments.py")
print("\nOr in PyCharm:")
print("  Right-click experiments/run_benign_experiments.py → Run")

