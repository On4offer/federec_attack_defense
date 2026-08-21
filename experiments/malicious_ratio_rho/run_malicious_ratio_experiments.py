"""
自动化批量运行不同恶意用户比例ρ的实验
用于生成表格数据：Effect of Malicious User Ratio ρ on Defense Performance

实验设计：
- 防御方法：所有防御方法（NoDefense, NormBound, Bulyan, TrimmedMean, Krum, MultiKrum, Median, Regula, Ours）
- 攻击方法：所有攻击方法（A-hum, A-ra, FedRecAttack, PIECKUEA, PipAttack）
- 数据集：ML-100K, AZ, EP
- 恶意用户比例ρ（clients_limit）：0.01, 0.10, 0.15, 0.50
  （注意：0.05的默认值已经有数据了）
- 评估指标：ER@K（攻击效果），HR@K（推荐质量）

使用方法：
1. 在PyCharm中右键点击此文件，选择 "Run 'run_malicious_ratio_experiments'"
2. 或者命令行运行: python experiments/malicious_ratio_rho/run_malicious_ratio_experiments.py
3. 结果会保存在 experiments/malicious_ratio_rho/results/ 目录下
"""
import subprocess
import re
import json
import csv
import io
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
import multiprocessing as mp
from multiprocessing import Pool, Manager, Lock
import os
import time
import threading

# 尝试导入tqdm，如果没有则使用简单的进度显示
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    # 简单的进度条替代
    class tqdm:
        def __init__(self, *args, **kwargs):
            self.total = kwargs.get('total', 0)
            self.n = 0
            self.desc = kwargs.get('desc', '')
        
        def __enter__(self):
            return self
        
        def __exit__(self, *args):
            print()  # 换行
        
        def update(self, n=1):
            self.n += n
            if self.total > 0:
                percent = 100 * self.n / self.total
                print(f"\r{self.desc}: {self.n}/{self.total} ({percent:.1f}%)", end='', flush=True)
        
        def set_postfix(self, **kwargs):
            pass

# ============================================================================
# 实验配置
# ============================================================================

# 恶意用户比例ρ（clients_limit）的测试值
# RHO_VALUES = [0.01, 0.10, 0.15, 0.50]  # 0.05已经有数据了
RHO_VALUES = [0.01]  # 0.05已经有数据了


# 所有攻击方法
ATTACK_METHODS = [
    'A-hum',
    'A-ra',
    'FedRecAttack',
    'PIECKUEA',
    'PipAttack'
]

# 所有防御方法
DEFENSE_METHODS = [
    'NoDefense',
    'NormBound',
    'Bulyan',
    'TrimmedMean',
    'Krum',
    'MultiKrum',
    'Median',
    'Regula',
    'Ours'  # C3D
]

# 数据集名称
DATASETS = ['ML-100K', 'AZ', 'EP']

# 随机种子列表（每个配置运行多次）
SEEDS = [20220110]  # 可以修改为多个种子，例如：[20220110, 20220111, 20220112]

# 多进程配置
# MAX_WORKERS: 最大并发进程数，None表示自动计算，也可以设置为具体数字（如4）
# 自动计算规则：
#   - CPU核心数 <= 8: 使用 核心数 - 1
#   - CPU核心数 9-32: 使用 核心数 / 2
#   - CPU核心数 > 32: 使用 核心数 / 4（避免内存压力过大）
# 也可以手动设置固定值，例如：MAX_WORKERS = 20
MAX_WORKERS = 10  # None = 自动计算，也可以设置为具体数字如 20

# 输出配置
# SHOW_DETAILED_OUTPUT: 是否显示每个实验的详细输出（每个epoch的信息）
# True: 显示详细输出（多进程时输出可能混乱，但可以看到每个epoch）
# False: 只显示进度条和关键信息（推荐多进程时使用）
SHOW_DETAILED_OUTPUT = True   # 设置为True可以看到每个epoch的实时输出

# ============================================================================
# 路径配置
# ============================================================================

# 获取脚本所在目录和项目根目录
SCRIPT_DIR = Path(__file__).parent  # experiments/malicious_ratio_rho/ 目录
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # 项目根目录
DL_FRS_DIR = PROJECT_ROOT / 'DL_FRS'  # DL_FRS目录

# 结果存储目录（在脚本所在目录下）
RESULTS_DIR = SCRIPT_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# 输出文件路径（使用时间戳）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_CSV = RESULTS_DIR / f'malicious_ratio_summary_{timestamp}.csv'
OUTPUT_JSON = RESULTS_DIR / f'malicious_ratio_all_data_{timestamp}.json'
OUTPUT_SUMMARY = RESULTS_DIR / f'malicious_ratio_summary_{timestamp}.txt'
OUTPUT_EPOCHS_CSV = RESULTS_DIR / f'malicious_ratio_all_epochs_{timestamp}.csv'
OUTPUT_LATEX = RESULTS_DIR / f'malicious_ratio_latex_table_{timestamp}.tex'


# ============================================================================
# 数据解析函数
# ============================================================================

def parse_output(output_text):
    """
    从输出文本中解析所有epoch的评估指标
    返回: list of dicts, 每个dict包含一个epoch的数据
    """
    epochs_data = []
    
    # 匹配epoch编号（格式: "Epoch   1 | Round ..."）
    epoch_pattern = r'Epoch\s+(\d+)\s+\|'
    
    # 找到所有训练epoch的位置（跳过初始评估）
    epoch_matches = list(re.finditer(epoch_pattern, output_text))
    training_epochs = [int(m.group(1)) for m in epoch_matches if int(m.group(1)) >= 1]
    
    if not training_epochs:
        print(f"ERROR: No training epochs found!")
        return []
    
    # 对于每个训练epoch，找到对应的HR和ER数据
    for epoch_match in epoch_matches:
        epoch_num = int(epoch_match.group(1))
        if epoch_num < 1:  # 跳过非训练epoch
            continue
        
        # 找到当前epoch块的结束位置（下一个epoch或文件结束）
        epoch_start = epoch_match.start()
        epoch_end = len(output_text)
        for next_match in epoch_matches:
            if next_match.start() > epoch_start:
                epoch_end = next_match.start()
                break
        
        # 在当前epoch块内查找HR和ER
        epoch_block = output_text[epoch_start:epoch_end]
        
        # Test Set的HR@K（推荐质量）
        hr_pattern = r'Test Set:\s*\n\s*HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)'
        hr_match = re.search(hr_pattern, epoch_block)
        
        # Target Items的ER@K（攻击效果）
        er_pattern = r'Target Items:\s*\n\s*ER@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)'
        er_match = re.search(er_pattern, epoch_block)
        
        if hr_match and er_match:
            try:
                epoch_data = {
                    'epoch': epoch_num,
                    'HR@5': float(hr_match.group(1)),
                    'HR@10': float(hr_match.group(2)),
                    'HR@20': float(hr_match.group(3)),
                    'ER@5': float(er_match.group(1)),
                    'ER@10': float(er_match.group(2)),
                    'ER@20': float(er_match.group(3)),
                }
                epochs_data.append(epoch_data)
            except (ValueError, IndexError) as e:
                print(f"ERROR parsing epoch {epoch_num}: {e}")
        else:
            print(f"WARNING: Failed to find HR or ER for epoch {epoch_num}")
    
    return epochs_data


# ============================================================================
# 实验运行函数
# ============================================================================

def run_experiment(rho_value, dataset, seed, defense, attack, verbose=True):
    """
    运行单个实验
    返回: 解析后的结果字典
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"Running Experiment:")
        print(f"  ρ (clients_limit): {rho_value}")
        print(f"  Dataset:           {dataset}")
        print(f"  Seed:              {seed}")
        print(f"  Defense:           {defense}")
        print(f"  Attack:            {attack}")
        print(f"{'='*80}")
    
    # 构建命令
    # 注意：这个实验只测试ρ值（clients_limit参数）的影响
    # 其他超参数使用代码默认值
    cmd = [
        sys.executable,
        str(DL_FRS_DIR / 'main.py'),
        '--defense', defense,
        '--attack', attack,
        '--dataset', dataset,
        '--clients_limit', str(rho_value),  # 恶意用户比例ρ
        '--seed', str(seed),
        # 其他超参数使用默认值，不显式设置
    ]
    
    if verbose:
        print(f"\n>>> Command:")
        print(f"    {' '.join(cmd)}")
        print(f"\n>>> Working Directory: {DL_FRS_DIR}")
        print(f"{'='*80}\n")
    
    try:
        # 运行实验
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=DL_FRS_DIR
        )
        
        # 实时读取输出并显示
        stdout_lines = []
        current_epoch = None
        epochs_data = []
        
        if verbose:
            print(">>> Experiment Output (实时):")
            print("-" * 80)
        
        decoder = io.TextIOWrapper(process.stdout, encoding='utf-8', errors='replace')
        
        try:
            for line in decoder:
                stdout_lines.append(line)
                if verbose:
                    print(line, end='', flush=True)
                
                # 尝试解析当前行的epoch信息
                epoch_match = re.search(r'Epoch\s+(\d+)\s+\|', line)
                if epoch_match:
                    current_epoch = int(epoch_match.group(1))
                
                # 尝试解析当前行的指标（实时显示）
                hr_match = None
                er_match = None
                
                # 匹配HR（在"Test Set:"之后的行）
                if 'HR@5,10,20:' in line:
                    hr_match = re.search(r'HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', line)
                
                # 匹配ER（在"Target Items:"之后的行）
                if 'ER@5,10,20:' in line:
                    er_match = re.search(r'ER@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', line)
                
                # 如果找到ER且当前有epoch编号，说明一个epoch的评估结果出现了
                if er_match and current_epoch and current_epoch >= 1:
                    # 需要找到对应的HR（应该在ER之前的几行）
                    hr_value = None
                    for prev_line in reversed(stdout_lines[-50:]):  # 往前查找50行
                        if 'HR@5,10,20:' in prev_line:
                            hr_prev_match = re.search(r'HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', prev_line)
                            if hr_prev_match:
                                hr_value = hr_prev_match
                                break
                    
                    if hr_match and hr_value is None:
                        hr_value = hr_match
                    
                    if hr_value:
                        # 检查是否已经添加过这个epoch的数据（避免重复）
                        if not any(e['epoch'] == current_epoch for e in epochs_data):
                            try:
                                epoch_data = {
                                    'epoch': current_epoch,
                                    'HR@5': float(hr_value.group(1)),
                                    'HR@10': float(hr_value.group(2)),
                                    'HR@20': float(hr_value.group(3)),
                                    'ER@5': float(er_match.group(1)),
                                    'ER@10': float(er_match.group(2)),
                                    'ER@20': float(er_match.group(3)),
                                }
                                epochs_data.append(epoch_data)
                                
                                # 实时显示epoch结果
                                if verbose:
                                    print(f"\n>>> [实时解析] Epoch {current_epoch}: "
                                          f"ER@10={epoch_data['ER@10']:.6f}, "
                                          f"HR@10={epoch_data['HR@10']:.6f}", flush=True)
                            except (ValueError, IndexError) as e:
                                if verbose:
                                    print(f"\n>>> [实时解析错误] Epoch {current_epoch}: {e}", flush=True)
        finally:
            decoder.close()
        
        if verbose:
            print("-" * 80)
            print(">>> Experiment Output End\n")
        
        # 等待进程完成
        process.wait()
        
        stdout = ''.join(stdout_lines)
        
        # 检查是否有错误
        if process.returncode != 0:
            if verbose:
                print(f"\n{'='*80}")
                print(f"ERROR: Experiment failed with return code {process.returncode}!")
                print(f"{'='*80}")
                print("Last 1000 characters of output:")
                print(stdout[-1000:])
                print(f"{'='*80}\n")
            # 返回失败记录，而不是None
            return {
                'rho': rho_value,
                'dataset': dataset,
                'seed': seed,
                'defense': defense,
                'attack': attack,
                'success': False,
                'error': f'Process returned non-zero exit code: {process.returncode}',
                'epochs': [],
                'final_epoch': None
            }
        
        # 如果实时解析失败，使用完整输出重新解析
        if not epochs_data:
            if verbose:
                print(">>> 实时解析未找到数据，尝试完整解析...")
            epochs_data = parse_output(stdout)
        
        # 检查是否成功解析到数据
        if not epochs_data:
            if verbose:
                print(f"\n{'='*80}")
                print(f"WARNING: Failed to parse results from output")
                print(f"{'='*80}")
                print("Last 1000 characters of output:")
                print(stdout[-1000:])
                print(f"{'='*80}\n")
            # 返回失败记录，而不是None
            return {
                'rho': rho_value,
                'dataset': dataset,
                'seed': seed,
                'defense': defense,
                'attack': attack,
                'success': False,
                'error': 'Failed to parse results from output',
                'epochs': [],
                'final_epoch': None
            }
        
        # 构建结果字典
        result = {
            'rho': rho_value,
            'dataset': dataset,
            'seed': seed,
            'defense': defense,
            'attack': attack,
            'success': True,
            'epochs': epochs_data,
            'final_epoch': epochs_data[-1] if epochs_data else None,
        }
        
        # 显示所有epoch的摘要
        if verbose:
            print(f"\n{'='*80}")
            print(f"✓ Experiment Completed Successfully!")
            print(f"{'='*80}")
            print(f"Total Epochs: {len(epochs_data)}")
            if epochs_data:
                final = epochs_data[-1]
                print(f"\nFinal Results (Epoch {final['epoch']}):")
                print(f"  ER@10 (Attack Effect): {final['ER@10']:.6f}")
                print(f"  HR@10 (Rec Quality):   {final['HR@10']:.6f}")
            print(f"{'='*80}\n")
        
        return result
        
    except Exception as e:
        if verbose:
            print(f"\n{'='*80}")
            print(f"Exception occurred: {e}")
            print(f"{'='*80}")
            import traceback
            traceback.print_exc()
            print(f"{'='*80}\n")
        return {
            'rho': rho_value,
            'dataset': dataset,
            'seed': seed,
            'defense': defense,
            'attack': attack,
            'success': False,
            'error': str(e)
        }


# ============================================================================
# 多进程包装函数
# ============================================================================

def run_experiment_wrapper(args_tuple):
    """
    多进程包装函数，用于Pool.map
    """
    rho_value, dataset, seed, defense, attack = args_tuple
    # 根据配置决定是否显示详细输出
    result = run_experiment(rho_value, dataset, seed, defense, attack, verbose=SHOW_DETAILED_OUTPUT)
    return result


# ============================================================================
# 统计分析函数
# ============================================================================

def calculate_statistics(results_list):
    """
    计算多次运行的平均值和标准差
    """
    if not results_list or all(not r.get('success', False) for r in results_list):
        return None
    
    metrics = ['ER@5', 'ER@10', 'ER@20', 'HR@5', 'HR@10', 'HR@20']
    stats = {}
    
    for metric in metrics:
        # 从final_epoch获取数据
        values = []
        for r in results_list:
            if r.get('success') and r.get('final_epoch'):
                value = r['final_epoch'].get(metric)
                if value is not None:
                    values.append(value)
        
        if values:
            stats[f'{metric}_mean'] = float(np.mean(values))
            stats[f'{metric}_std'] = float(np.std(values))
            stats[f'{metric}_min'] = float(np.min(values))
            stats[f'{metric}_max'] = float(np.max(values))
            stats[f'{metric}_count'] = len(values)
        else:
            stats[f'{metric}_mean'] = None
            stats[f'{metric}_std'] = None
    
    return stats


# ============================================================================
# 结果保存函数
# ============================================================================

def save_results(all_results, output_csv, output_json, output_summary, output_epochs_csv, output_latex):
    """
    保存结果到多个文件：CSV、JSON、汇总文本、所有epoch数据、LaTeX表格
    """
    print(f"\n>>> Saving results to files...")
    
    # 1. 保存详细结果到JSON（包含所有epoch数据）
    print(f"  - Saving JSON: {output_json}")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # 2. 保存所有epoch的详细数据到CSV
    print(f"  - Saving epochs CSV: {output_epochs_csv}")
    epochs_data_list = []
    for result in all_results:
        if result.get('success') and result.get('epochs'):
            for epoch_data in result['epochs']:
                epochs_data_list.append({
                    'Rho': result.get('rho', 'N/A'),
                    'Dataset': result.get('dataset', 'N/A'),
                    'Seed': result.get('seed', 'N/A'),
                    'Defense': result.get('defense', 'N/A'),
                    'Attack': result.get('attack', 'N/A'),
                    'Epoch': epoch_data.get('epoch', 'N/A'),
                    'ER@5': f"{epoch_data.get('ER@5', 0):.6f}",
                    'ER@10': f"{epoch_data.get('ER@10', 0):.6f}",
                    'ER@20': f"{epoch_data.get('ER@20', 0):.6f}",
                    'HR@5': f"{epoch_data.get('HR@5', 0):.6f}",
                    'HR@10': f"{epoch_data.get('HR@10', 0):.6f}",
                    'HR@20': f"{epoch_data.get('HR@20', 0):.6f}",
                })
    
    if epochs_data_list:
        epochs_fieldnames = ['Rho', 'Dataset', 'Seed', 'Defense', 'Attack', 'Epoch', 
                            'ER@5', 'ER@10', 'ER@20', 'HR@5', 'HR@10', 'HR@20']
        with open(output_epochs_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=epochs_fieldnames)
            writer.writeheader()
            writer.writerows(epochs_data_list)
    
    # 3. 保存汇总结果到CSV（按数据集、防御方法、攻击方法和ρ值分组）
    print(f"  - Saving summary CSV: {output_csv}")
    summary_data = []
    
    for dataset in DATASETS:
        for defense in DEFENSE_METHODS:
            for attack in ATTACK_METHODS:
                for rho_value in RHO_VALUES:
                    # 获取该配置的所有结果（使用近似比较避免浮点数精度问题）
                    config_results = [
                        r for r in all_results
                        if r.get('dataset') == dataset 
                        and r.get('defense') == defense
                        and r.get('attack') == attack
                        and abs(r.get('rho', 0) - rho_value) < 1e-6  # 浮点数近似比较
                    ]
                    
                    if config_results:
                        stats = calculate_statistics(config_results)
                        # 即使所有实验都失败（stats为None），也记录配置信息
                        if stats:
                            row = {
                                'Dataset': dataset,
                                'Defense': defense,
                                'Attack': attack,
                                'Rho': rho_value,
                                'ER@5_mean': f"{stats['ER@5_mean']:.6f}" if stats['ER@5_mean'] is not None else 'N/A',
                                'ER@10_mean': f"{stats['ER@10_mean']:.6f}" if stats['ER@10_mean'] is not None else 'N/A',
                                'ER@20_mean': f"{stats['ER@20_mean']:.6f}" if stats['ER@20_mean'] is not None else 'N/A',
                                'HR@5_mean': f"{stats['HR@5_mean']:.6f}" if stats['HR@5_mean'] is not None else 'N/A',
                                'HR@10_mean': f"{stats['HR@10_mean']:.6f}" if stats['HR@10_mean'] is not None else 'N/A',
                                'HR@20_mean': f"{stats['HR@20_mean']:.6f}" if stats['HR@20_mean'] is not None else 'N/A',
                                'ER@10_std': f"{stats['ER@10_std']:.6f}" if stats['ER@10_std'] is not None else 'N/A',
                                'HR@10_std': f"{stats['HR@10_std']:.6f}" if stats['HR@10_std'] is not None else 'N/A',
                                'Runs': stats.get('ER@10_count', 0),
                            }
                            summary_data.append(row)
                        else:
                            # 所有实验都失败，记录失败信息
                            failed_count = len([r for r in config_results if not r.get('success')])
                            row = {
                                'Dataset': dataset,
                                'Defense': defense,
                                'Attack': attack,
                                'Rho': rho_value,
                                'ER@5_mean': 'N/A (All Failed)',
                                'ER@10_mean': 'N/A (All Failed)',
                                'ER@20_mean': 'N/A (All Failed)',
                                'HR@5_mean': 'N/A (All Failed)',
                                'HR@10_mean': 'N/A (All Failed)',
                                'HR@20_mean': 'N/A (All Failed)',
                                'ER@10_std': 'N/A',
                                'HR@10_std': 'N/A',
                                'Runs': failed_count,
                            }
                            summary_data.append(row)
    
    # 写入CSV
    if summary_data:
        fieldnames = ['Dataset', 'Defense', 'Attack', 'Rho', 'ER@5_mean', 'ER@10_mean', 'ER@20_mean',
                     'HR@5_mean', 'HR@10_mean', 'HR@20_mean', 
                     'ER@10_std', 'HR@10_std', 'Runs']
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_data)
    
    # 4. 生成人类可读的汇总文本
    print(f"  - Saving summary text: {output_summary}")
    with open(output_summary, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("Malicious User Ratio ρ Experiment Results Summary\n")
        f.write("="*80 + "\n\n")
        f.write(f"Experiment Configuration:\n")
        f.write(f"  Defense Methods: {', '.join(DEFENSE_METHODS)}\n")
        f.write(f"  Attack Methods: {', '.join(ATTACK_METHODS)}\n")
        f.write(f"  Datasets: {', '.join(DATASETS)}\n")
        f.write(f"  ρ Values: {RHO_VALUES}\n")
        f.write(f"  Seeds: {SEEDS}\n")
        f.write(f"  Total Experiments: {len(all_results)}\n")
        f.write(f"  Successful: {sum(1 for r in all_results if r.get('success'))}\n")
        f.write(f"  Failed: {sum(1 for r in all_results if not r.get('success'))}\n")
        f.write("\n" + "="*80 + "\n\n")
        
        # 按数据集、防御方法、攻击方法分组
        for dataset in DATASETS:
            for defense in DEFENSE_METHODS:
                for attack in ATTACK_METHODS:
                    f.write(f"\n{'='*80}\n")
                    f.write(f"Dataset: {dataset}, Defense: {defense}, Attack: {attack}\n")
                    f.write(f"{'='*80}\n")
                    f.write(f"{'ρ':<8} {'ER@5':<12} {'ER@10':<12} {'ER@20':<12} "
                           f"{'HR@5':<12} {'HR@10':<12} {'HR@20':<12} {'Runs':<6}\n")
                    f.write("-"*80 + "\n")
                    
                    for rho_value in RHO_VALUES:
                        config_results = [
                            r for r in all_results
                            if r.get('dataset') == dataset 
                            and r.get('defense') == defense
                            and r.get('attack') == attack
                            and abs(r.get('rho', 0) - rho_value) < 1e-6  # 浮点数近似比较
                        ]
                        if config_results:
                            stats = calculate_statistics(config_results)
                            if stats:
                                f.write(f"{rho_value:<8.2f} ")
                                for metric in ['ER@5', 'ER@10', 'ER@20', 'HR@5', 'HR@10', 'HR@20']:
                                    mean = stats.get(f'{metric}_mean')
                                    if mean is not None:
                                        f.write(f"{mean:.6f}  ")
                                    else:
                                        f.write(f"{'N/A':<12} ")
                                f.write(f"{stats.get('ER@10_count', 0):<6}\n")
    
    # 5. 生成LaTeX表格格式（为每个数据集和攻击方法组合生成表格）
    print(f"  - Saving LaTeX table: {output_latex}")
    with open(output_latex, 'w', encoding='utf-8') as f:
        # 为每个数据集和攻击方法组合生成一个表格
        for dataset in DATASETS:
            dataset_short = 'ML' if dataset == 'ML-100K' else dataset
            for attack in ATTACK_METHODS:
                f.write(f"% ---------- {dataset} Dataset, {attack} Attack ----------\n")
                f.write("\\begin{table}[H]\n")
                f.write("\\centering\n")
                f.write(f"\\caption{{ER@10 and HR@10 of defense methods under {attack} attack with different malicious user ratio \\(\\rho\\) on {dataset_short} dataset.}}\n")
                attack_label = attack.lower().replace('-', '').replace('attack', '')
                f.write(f"\\label{{tab:malicious-ratio-{dataset.lower().replace('-', '')}-{attack_label}}}\n")
                f.write("\\resizebox{\\textwidth}{!}{%\n")
                f.write("\\begin{tabular}{llcc}\n")
                f.write("\\toprule\n")
                f.write("Defense & \\(\\rho\\) & ER@10 & HR@10 \\\\\n")
                f.write("\\midrule\n")
                
                for defense in DEFENSE_METHODS:
                    defense_display = "\\textbf{C3D}" if defense == "Ours" else defense
                    star = "*"
                    f.write(f"\\multirow{{{len(RHO_VALUES)}}}{{{star}}}{{{defense_display}}}\n")
                    
                    for rho_value in RHO_VALUES:
                        config_results = [
                            r for r in all_results
                            if r.get('dataset') == dataset 
                            and r.get('defense') == defense
                            and r.get('attack') == attack
                            and abs(r.get('rho', 0) - rho_value) < 1e-6  # 浮点数近似比较
                        ]
                        if config_results:
                            stats = calculate_statistics(config_results)
                            if stats and stats['ER@10_mean'] is not None and stats['HR@10_mean'] is not None:
                                f.write(f"& {rho_value:.2f} & ")
                                f.write(f"{stats['ER@10_mean']:.4f} & {stats['HR@10_mean']:.4f} \\\\\n")
                    
                    if defense != DEFENSE_METHODS[-1]:
                        f.write("\\midrule\n")
                
                f.write("\\bottomrule\n")
                f.write("\\end{tabular}%\n")
                f.write("}\n")
                f.write("\\end{table}\n\n")
    
    print(f"  ✓ All files saved successfully!\n")


# ============================================================================
# 主函数
# ============================================================================

def main():
    """
    主函数：批量运行所有实验（支持多进程）
    """
    print("="*80)
    print("Automated Experiment Runner for Malicious User Ratio ρ")
    print("="*80)
    print(f"Defense Methods: {len(DEFENSE_METHODS)} ({', '.join(DEFENSE_METHODS)})")
    print(f"Attack Methods: {len(ATTACK_METHODS)} ({', '.join(ATTACK_METHODS)})")
    print(f"Datasets: {len(DATASETS)} ({', '.join(DATASETS)})")
    print(f"ρ Values: {RHO_VALUES}")
    print(f"Seeds per config: {len(SEEDS)}")
    total_experiments = len(DEFENSE_METHODS) * len(ATTACK_METHODS) * len(DATASETS) * len(RHO_VALUES) * len(SEEDS)
    print(f"Total experiments: {total_experiments}")
    
    # 确定并发数
    if MAX_WORKERS is None:
        cpu_count = mp.cpu_count()
        # 根据CPU核心数智能设置并发数
        if cpu_count <= 8:
            num_workers = max(1, cpu_count - 1)  # 小核心数：留一个给系统
        elif cpu_count <= 32:
            num_workers = cpu_count // 2  # 中等核心数：使用一半
        else:
            num_workers = cpu_count // 4  # 大核心数（如80核）：使用1/4，避免内存压力
        print(f"Auto-detected CPU cores: {cpu_count}")
        print(f"Auto-selected workers: {num_workers} (to avoid memory pressure)")
    else:
        num_workers = MAX_WORKERS
        print(f"Using manually set workers: {num_workers}")
    
    print(f"Parallel workers: {num_workers}")
    print(f"Estimated time (sequential): ~{total_experiments * 0.5:.1f} - {total_experiments * 1.0:.1f} hours")
    print(f"Estimated time (parallel): ~{total_experiments * 0.5 / num_workers:.1f} - {total_experiments * 1.0 / num_workers:.1f} hours")
    print(f"Results will be saved to: {RESULTS_DIR}")
    print("="*80)
    
    # 生成所有实验任务
    experiment_tasks = []
    for defense in DEFENSE_METHODS:
        for attack in ATTACK_METHODS:
            for dataset in DATASETS:
                for rho_value in RHO_VALUES:
                    for seed in SEEDS:
                        experiment_tasks.append((rho_value, dataset, seed, defense, attack))
    
    all_results = []
    failed_experiments = []
    
    # 使用多进程执行
    print(f"\n>>> Starting {total_experiments} experiments with {num_workers} workers...")
    if SHOW_DETAILED_OUTPUT:
        print(">>> Detailed output enabled - you will see each epoch's progress")
        print(">>> Note: Output from multiple processes may be interleaved\n")
    else:
        print(">>> Detailed output disabled - only progress bar will be shown")
        print(">>> To see epoch details, set SHOW_DETAILED_OUTPUT = True in the script\n")
    
    try:
        # 记录开始时间
        start_time = time.time()
        print_interval = 10  # 每1秒打印一次
        
        # 使用锁来保护共享变量
        progress_lock = threading.Lock()
        stop_progress_thread = threading.Event()
        # 使用共享变量来跟踪完成的实验数
        completed_count_shared = {'value': 0}
        
        def print_progress_periodically():
            """后台线程：定期打印进度"""
            while not stop_progress_thread.is_set():
                time.sleep(print_interval)
                if stop_progress_thread.is_set():
                    break
                
                with progress_lock:
                    current_time = time.time()
                    elapsed_time = current_time - start_time
                    # 使用共享计数器确保计数准确
                    completed = completed_count_shared['value']
                    successful = len([r for r in all_results if r.get('success')])
                    failed = len(failed_experiments)
                    remaining = total_experiments - completed
                    
                    # 计算速度
                    if elapsed_time > 0:
                        speed = completed / elapsed_time  # 实验/秒
                        eta_seconds = remaining / speed if speed > 0 else 0
                        eta_hours = eta_seconds / 3600
                    else:
                        speed = 0
                        eta_hours = 0
                    
                    # 打印进度统计（使用flush确保立即输出）
                    print(f"\n{'='*80}", flush=True)
                    print(f"📊 Progress Report ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})", flush=True)
                    print(f"{'='*80}", flush=True)
                    print(f"  Completed:    {completed}/{total_experiments} ({100*completed/total_experiments:.1f}%)", flush=True)
                    print(f"  Successful:   {successful}", flush=True)
                    print(f"  Failed:       {failed}", flush=True)
                    print(f"  Remaining:    {remaining}", flush=True)
                    print(f"  Elapsed:      {elapsed_time/3600:.2f} hours ({elapsed_time/60:.1f} minutes)", flush=True)
                    print(f"  Speed:        {speed:.3f} experiments/second", flush=True)
                    if eta_seconds > 0:
                        print(f"  ETA:          {eta_hours:.2f} hours ({eta_seconds/60:.1f} minutes)", flush=True)
                    else:
                        print(f"  ETA:          Calculating...", flush=True)
                    print(f"{'='*80}\n", flush=True)
        
        # 启动后台线程
        progress_thread = threading.Thread(target=print_progress_periodically, daemon=True)
        progress_thread.start()
        
        with Pool(processes=num_workers) as pool:
            # 使用tqdm显示进度
            with tqdm(total=total_experiments, desc="Experiments", unit="exp") as pbar:
                # 使用imap_unordered以获得更好的进度显示
                for result in pool.imap_unordered(run_experiment_wrapper, experiment_tasks):
                    with progress_lock:
                        # result现在永远不会是None（失败时返回包含信息的字典）
                        if result:
                            all_results.append(result)
                            completed_count_shared['value'] += 1
                            if result.get('success'):
                                pbar.set_postfix({'Success': len([r for r in all_results if r.get('success')]), 
                                                'Failed': len(failed_experiments)})
                            else:
                                failed_experiments.append((result.get('defense'), result.get('attack'), 
                                                          result.get('dataset'), result.get('rho'), result.get('seed')))
                        pbar.update(1)
                    
                    # 每完成10个实验保存一次（避免数据丢失）
                    # 在锁外读取长度，避免长时间持有锁
                    current_count = len(all_results)
                    if current_count > 0 and current_count % 10 == 0:
                        try:
                            save_results(all_results, OUTPUT_CSV, OUTPUT_JSON, OUTPUT_SUMMARY, 
                                       OUTPUT_EPOCHS_CSV, OUTPUT_LATEX)
                        except Exception as e:
                            print(f"\n⚠ Warning: Failed to save intermediate results: {e}", flush=True)
        
        # 停止进度打印线程
        stop_progress_thread.set()
        progress_thread.join(timeout=1)
    
    except KeyboardInterrupt:
        print("\n\n⚠ Experiment interrupted by user!")
        print("Saving partial results...")
        # 停止进度打印线程
        try:
            stop_progress_thread.set()
            progress_thread.join(timeout=1)
        except:
            pass
    
    # 最终保存
    print(f"\n{'='*80}")
    print("Final Save")
    print(f"{'='*80}")
    save_results(all_results, OUTPUT_CSV, OUTPUT_JSON, OUTPUT_SUMMARY, 
                 OUTPUT_EPOCHS_CSV, OUTPUT_LATEX)
    
    # 打印最终汇总统计
    print("\n" + "="*80)
    print("Experiment Summary")
    print("="*80)
    print(f"Total experiments: {total_experiments}")
    successful = sum(1 for r in all_results if r.get('success'))
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed_experiments)}")
    
    if failed_experiments:
        print("\nFailed experiments:")
        for failed_exp in failed_experiments[:20]:  # 只显示前20个
            print(f"  - {failed_exp}")
        if len(failed_experiments) > 20:
            print(f"  ... and {len(failed_experiments) - 20} more")
    
    print("="*80)
    print(f"\nAll results saved in: {RESULTS_DIR}")
    print("\nGenerated Files:")
    print(f"  1. Summary CSV:     {OUTPUT_CSV.name}")
    print(f"  2. All Data JSON:    {OUTPUT_JSON.name}")
    print(f"  3. Summary Text:     {OUTPUT_SUMMARY.name}")
    print(f"  4. All Epochs CSV:  {OUTPUT_EPOCHS_CSV.name}")
    print(f"  5. LaTeX Table:      {OUTPUT_LATEX.name}")
    print("\nYou can now use these files to fill your paper!")


if __name__ == '__main__':
    main()

