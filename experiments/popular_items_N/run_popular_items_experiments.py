"""
自动化批量运行不同Popular Item Count (N)的实验
用于生成表格数据：Effect of Popular Item Count N on Defense Performance

实验设计：
- 防御方法：固定为 Ours
- 攻击方法：PIECKUEA, PIECKIPE
  （注意：只有这两个攻击方法使用 popular items (args.size)）
  （A-hum、A-ra、FedRecAttack、PipAttackEB 不使用 popular items，
   因此它们的结果不会因 N 值改变而改变，在这个实验中无参考价值）
- 数据集：ML-100K, AZ, EP
- N值（Popular Item Count）：5, 10, 50, 250
- 评估指标：ER@10（攻击效果），HR@10（推荐质量）

使用方法：
1. 在PyCharm中右键点击此文件，选择 "Run 'run_popular_items_experiments'"
2. 或者命令行运行: python experiments/popular_items_N/run_popular_items_experiments.py
3. 结果会保存在 experiments/popular_items_N/results/ 目录下
"""
import subprocess
import re
import json
import csv
import os
import io
from datetime import datetime
from pathlib import Path
import sys
import numpy as np

# ============================================================================
# 实验配置
# ============================================================================

# 攻击方法列表
# 注意：只有 PIECKUEA 和 PIECKIPE 使用 popular items (args.size)
# A-hum、A-ra、PipAttackEB 和 FedRecAttack 不使用 popular items，
# 因此它们的结果不会因 N 值改变而改变，在这个实验中无参考价值
ATTACK_METHODS = [
    'PIECKUEA',
    'PIECKIPE'
]

# 数据集名称
DATASETS = ['ML-100K', 'AZ', 'EP']

# N值（Popular Item Count）
N_VALUES = [5, 10, 50, 250]

# 防御方法（固定为Ours）
DEFENSE_METHOD = 'Ours'

# 随机种子列表（每个配置运行多次）
SEEDS = [20220110]  # 可以修改为多个种子，例如：[20220110, 20220111, 20220112]

# ============================================================================
# 路径配置
# ============================================================================

# 获取脚本所在目录和项目根目录
SCRIPT_DIR = Path(__file__).parent  # experiments/popular_items_N/ 目录
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # 项目根目录
DL_FRS_DIR = PROJECT_ROOT / 'DL_FRS'  # DL_FRS目录

# 结果存储目录（在脚本所在目录下）
RESULTS_DIR = SCRIPT_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# 输出文件路径（使用时间戳）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_CSV = RESULTS_DIR / f'popular_items_summary_{timestamp}.csv'
OUTPUT_JSON = RESULTS_DIR / f'popular_items_all_data_{timestamp}.json'
OUTPUT_SUMMARY = RESULTS_DIR / f'popular_items_summary_{timestamp}.txt'
OUTPUT_EPOCHS_CSV = RESULTS_DIR / f'popular_items_all_epochs_{timestamp}.csv'
OUTPUT_LATEX = RESULTS_DIR / f'popular_items_latex_table_{timestamp}.tex'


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
    # 关键：需要在每个epoch块内查找HR和ER，避免匹配到初始评估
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
        
        # Test Set的HR@10（推荐质量）
        hr_pattern = r'Test Set:\s*\n\s*HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)'
        hr_match = re.search(hr_pattern, epoch_block)
        
        # Target Items的ER@10（攻击效果）
        er_pattern = r'Target Items:\s*\n\s*ER@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)'
        er_match = re.search(er_pattern, epoch_block)
        
        if hr_match and er_match:
            try:
                epoch_data = {
                    'epoch': epoch_num,
                    'HR@5': float(hr_match.group(1)),
                    'HR@10': float(hr_match.group(2)),  # 主要关注的指标
                    'HR@20': float(hr_match.group(3)),
                    'ER@5': float(er_match.group(1)),
                    'ER@10': float(er_match.group(2)),  # 主要关注的指标
                    'ER@20': float(er_match.group(3)),
                }
                epochs_data.append(epoch_data)
            except (ValueError, IndexError) as e:
                print(f"ERROR parsing epoch {epoch_num}: {e}")
                print(f"  HR match groups: {hr_match.groups() if hr_match else None}")
                print(f"  ER match groups: {er_match.groups() if er_match else None}")
        else:
            print(f"WARNING: Failed to find HR or ER for epoch {epoch_num}")
            print(f"  HR match: {hr_match is not None}, ER match: {er_match is not None}")
    
    # 验证：应该找到与训练epoch数量相同的数据
    if len(epochs_data) != len(training_epochs):
        print(f"WARNING: Data count mismatch - Found {len(epochs_data)} epochs, Expected {len(training_epochs)}")
    
    return epochs_data


# ============================================================================
# 实验运行函数
# ============================================================================

def run_experiment(attack, dataset, n_value, seed, defense='Ours'):
    """
    运行单个实验
    返回: 解析后的结果字典
    """
    print(f"\n{'='*80}")
    print(f"Running Experiment:")
    print(f"  Attack:    {attack}")
    print(f"  Dataset:   {dataset}")
    print(f"  N (size):  {n_value}")
    print(f"  Seed:      {seed}")
    print(f"  Defense:   {defense}")
    print(f"{'='*80}")
    
    # 构建命令
    # 注意：这个实验只测试N值（size参数）的影响
    # 其他超参数使用代码默认值：
    #   sigma=0.05, count_alpha=0.5, ipe_mu=45.0, uea_mu=45.0, gamma=1.0
    cmd = [
        sys.executable,
        str(DL_FRS_DIR / 'main.py'),
        '--defense', defense,
        '--attack', attack,
        '--dataset', dataset,
        '--size', str(n_value),  # N值参数（Popular Item Count）
        '--seed', str(seed),
        # 其他超参数使用默认值，不显式设置
    ]
    
    print(f"\n>>> Command:")
    print(f"    {' '.join(cmd)}")
    print(f"\n>>> Working Directory: {DL_FRS_DIR}")
    print(f"{'='*80}\n")
    
    try:
        # 运行实验 - 实时输出stdout和stderr
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # 将stderr合并到stdout
            cwd=DL_FRS_DIR  # 在DL_FRS目录运行
        )
        
        # 实时读取输出并显示
        stdout_lines = []
        current_epoch = None
        epochs_data = []
        
        print(">>> Experiment Output (实时):")
        print("-" * 80)
        
        # 使用UTF-8编码读取，遇到错误时替换或忽略
        decoder = io.TextIOWrapper(process.stdout, encoding='utf-8', errors='replace')
        
        try:
            for line in decoder:
                stdout_lines.append(line)
                # 实时输出到控制台
                print(line, end='', flush=True)
                
                # 尝试解析当前行的epoch信息（格式: "Epoch   1 | Round ..."）
                epoch_match = re.search(r'Epoch\s+(\d+)\s+\|', line)
                if epoch_match:
                    current_epoch = int(epoch_match.group(1))
                
                # 尝试解析当前行的指标（实时显示）
                # 注意：HR和ER在不同行，需要分别匹配
                hr_match = None
                er_match = None
                
                # 匹配HR（在"Test Set:"之后的行）
                if 'HR@5,10,20:' in line:
                    hr_match = re.search(r'HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', line)
                
                # 匹配ER（在"Target Items:"之后的行）
                if 'ER@5,10,20:' in line:
                    er_match = re.search(r'ER@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', line)
                
                # 如果找到ER且当前有epoch编号，说明一个epoch的评估结果出现了
                # 需要确保这是在训练epoch中（不是初始评估）
                if er_match and current_epoch and current_epoch >= 1:
                    # 需要找到对应的HR（应该在ER之前的几行）
                    # 从当前行往前查找HR
                    hr_value = None
                    for prev_line in reversed(stdout_lines[-50:]):  # 往前查找50行
                        # 查找HR（在"Test Set:"之后）
                        if 'HR@5,10,20:' in prev_line:
                            hr_prev_match = re.search(r'HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', prev_line)
                            if hr_prev_match:
                                hr_value = hr_prev_match
                                break
                    
                    # 如果当前行有HR，也尝试匹配（这种情况应该不会发生，因为HR在ER之前）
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
                                print(f"\n>>> [实时解析] Epoch {current_epoch}: "
                                      f"ER@10={epoch_data['ER@10']:.6f}, "
                                      f"HR@10={epoch_data['HR@10']:.6f}", flush=True)
                            except (ValueError, IndexError) as e:
                                print(f"\n>>> [实时解析错误] Epoch {current_epoch}: {e}", flush=True)
        finally:
            decoder.close()
        
        print("-" * 80)
        print(">>> Experiment Output End\n")
        
        # 等待进程完成
        process.wait()
        
        stdout = ''.join(stdout_lines)
        
        # 检查是否有错误
        if process.returncode != 0:
            print(f"\n{'='*80}")
            print(f"ERROR: Experiment failed with return code {process.returncode}!")
            print(f"{'='*80}")
            print("Last 1000 characters of output:")
            print(stdout[-1000:])
            print(f"{'='*80}\n")
            return None
        
        # 如果实时解析失败，使用完整输出重新解析
        if not epochs_data:
            print(">>> 实时解析未找到数据，尝试完整解析...")
            epochs_data = parse_output(stdout)
        
        # 检查是否成功解析到数据
        if not epochs_data:
            print(f"\n{'='*80}")
            print(f"WARNING: Failed to parse results from output")
            print(f"{'='*80}")
            print("Last 1000 characters of output:")
            print(stdout[-1000:])
            print(f"{'='*80}\n")
            return None
        
        # 验证：确保数据是按epoch顺序排列的，且没有重复
        if epochs_data:
            epoch_nums = [e['epoch'] for e in epochs_data]
            if len(epoch_nums) != len(set(epoch_nums)):
                print(f"WARNING: Duplicate epochs found! Epochs: {epoch_nums}")
                # 去重，保留最后一个
                seen = set()
                unique_epochs_data = []
                for e in reversed(epochs_data):
                    if e['epoch'] not in seen:
                        seen.add(e['epoch'])
                        unique_epochs_data.insert(0, e)
                epochs_data = unique_epochs_data
                print(f"  After deduplication: {len(epochs_data)} epochs")
            
            # 确保按epoch顺序排列
            epochs_data.sort(key=lambda x: x['epoch'])
            
            # 显示解析到的epoch信息
            print(f">>> Parsed {len(epochs_data)} epochs: {[e['epoch'] for e in epochs_data]}")
            
            # 显示前3个和最后3个epoch的数据，验证数据是否在变化
            if len(epochs_data) > 6:
                print(f">>> First 3 epochs data:")
                for i, ep in enumerate(epochs_data[:3]):
                    print(f"  Epoch {ep['epoch']}: ER@10={ep['ER@10']:.6f}, HR@10={ep['HR@10']:.6f}")
                print(f">>> Last 3 epochs data:")
                for i, ep in enumerate(epochs_data[-3:]):
                    print(f"  Epoch {ep['epoch']}: ER@10={ep['ER@10']:.6f}, HR@10={ep['HR@10']:.6f}")
            
            # 验证数据完整性
            final = epochs_data[-1]
            # 检查关键指标是否存在
            if 'ER@10' not in final or 'HR@10' not in final:
                print(f"\n{'='*80}")
                print(f"ERROR: Missing key metrics in final epoch!")
                print(f"  Final epoch keys: {final.keys()}")
                print(f"{'='*80}\n")
                return None
            
            # 检查数据是否合理（ER@10和HR@10应该在0-1之间）
            if not (0 <= final['ER@10'] <= 1) or not (0 <= final['HR@10'] <= 1):
                print(f"\n{'='*80}")
                print(f"WARNING: Values out of expected range!")
                print(f"  ER@10={final['ER@10']:.6f}, HR@10={final['HR@10']:.6f}")
                print(f"{'='*80}\n")
        
        # 构建结果字典
        result = {
            'attack': attack,
            'dataset': dataset,
            'N': n_value,
            'seed': seed,
            'defense': defense,
            'success': True,
            'epochs': epochs_data,  # 所有epoch的数据
            'final_epoch': epochs_data[-1] if epochs_data else None,  # 最后一个epoch的数据
        }
        
        # 显示所有epoch的摘要
        print(f"\n{'='*80}")
        print(f"✓ Experiment Completed Successfully!")
        print(f"{'='*80}")
        print(f"Total Epochs: {len(epochs_data)}")
        if epochs_data:
            final = epochs_data[-1]
            print(f"\nFinal Results (Epoch {final['epoch']}):")
            print(f"  ER@10 (Attack Effect): {final['ER@10']:.6f}")
            print(f"  HR@10 (Rec Quality):   {final['HR@10']:.6f}")
            
            # 验证参数设置
            print(f"\nExperiment Parameters:")
            print(f"  Attack: {attack}")
            print(f"  Dataset: {dataset}")
            print(f"  N (size): {n_value}")
            print(f"  Defense: {defense}")
            print(f"  Seed: {seed}")
            
            # 显示前几个epoch的结果（如果有很多epoch）
            if len(epochs_data) > 5:
                print(f"\nFirst 3 epochs:")
                for i, ep in enumerate(epochs_data[:3]):
                    print(f"  Epoch {ep['epoch']}: ER@10={ep['ER@10']:.6f}, HR@10={ep['HR@10']:.6f}")
        print(f"{'='*80}\n")
        
        return result
        
    except Exception as e:
        print(f"\n{'='*80}")
        print(f"Exception occurred: {e}")
        print(f"{'='*80}")
        import traceback
        traceback.print_exc()
        print(f"{'='*80}\n")
        return {
            'attack': attack,
            'dataset': dataset,
            'N': n_value,
            'seed': seed,
            'defense': defense,
            'success': False,
            'error': str(e)
        }


# ============================================================================
# 统计分析函数
# ============================================================================

def calculate_statistics(results_list):
    """
    计算多次运行的平均值和标准差
    """
    if not results_list or all(not r.get('success', False) for r in results_list):
        return None
    
    metrics = ['ER@10', 'HR@10']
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
                    'Attack': result.get('attack', 'N/A'),
                    'Dataset': result.get('dataset', 'N/A'),
                    'N': result.get('N', 'N/A'),
                    'Seed': result.get('seed', 'N/A'),
                    'Defense': result.get('defense', 'N/A'),
                    'Epoch': epoch_data.get('epoch', 'N/A'),
                    'ER@5': f"{epoch_data.get('ER@5', 0):.6f}",
                    'ER@10': f"{epoch_data.get('ER@10', 0):.6f}",
                    'ER@20': f"{epoch_data.get('ER@20', 0):.6f}",
                    'HR@5': f"{epoch_data.get('HR@5', 0):.6f}",
                    'HR@10': f"{epoch_data.get('HR@10', 0):.6f}",
                    'HR@20': f"{epoch_data.get('HR@20', 0):.6f}",
                })
    
    if epochs_data_list:
        epochs_fieldnames = ['Attack', 'Dataset', 'N', 'Seed', 'Defense', 'Epoch', 
                            'ER@5', 'ER@10', 'ER@20', 'HR@5', 'HR@10', 'HR@20']
        with open(output_epochs_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=epochs_fieldnames)
            writer.writeheader()
            writer.writerows(epochs_data_list)
    
    # 3. 保存汇总结果到CSV（按数据集、N值、攻击方法分组）
    print(f"  - Saving summary CSV: {output_csv}")
    summary_data = []
    
    for dataset in DATASETS:
        for n_value in N_VALUES:
            for attack in ATTACK_METHODS:
                # 获取该配置的所有结果
                config_results = [
                    r for r in all_results
                    if r.get('dataset') == dataset 
                    and r.get('N') == n_value 
                    and r.get('attack') == attack
                ]
                
                if config_results:
                    stats = calculate_statistics(config_results)
                    if stats:
                        row = {
                            'Dataset': dataset,
                            'N': n_value,
                            'Attack': attack,
                            'ER@10_mean': f"{stats['ER@10_mean']:.6f}" if stats['ER@10_mean'] is not None else 'N/A',
                            'ER@10_std': f"{stats['ER@10_std']:.6f}" if stats['ER@10_std'] is not None else 'N/A',
                            'HR@10_mean': f"{stats['HR@10_mean']:.6f}" if stats['HR@10_mean'] is not None else 'N/A',
                            'HR@10_std': f"{stats['HR@10_std']:.6f}" if stats['HR@10_std'] is not None else 'N/A',
                            'Runs': stats.get('ER@10_count', 0),
                        }
                        summary_data.append(row)
    
    # 写入CSV
    if summary_data:
        fieldnames = ['Dataset', 'N', 'Attack', 'ER@10_mean', 'ER@10_std', 'HR@10_mean', 'HR@10_std', 'Runs']
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_data)
    
    # 4. 生成人类可读的汇总文本
    print(f"  - Saving summary text: {output_summary}")
    with open(output_summary, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("Popular Item Count (N) Experiment Results Summary\n")
        f.write("="*80 + "\n\n")
        f.write(f"Experiment Configuration:\n")
        f.write(f"  Defense Method: {DEFENSE_METHOD}\n")
        f.write(f"  Attack Methods: {', '.join(ATTACK_METHODS)}\n")
        f.write(f"  Datasets: {', '.join(DATASETS)}\n")
        f.write(f"  N Values: {N_VALUES}\n")
        f.write(f"  Seeds: {SEEDS}\n")
        f.write(f"  Total Experiments: {len(all_results)}\n")
        f.write(f"  Successful: {sum(1 for r in all_results if r.get('success'))}\n")
        f.write(f"  Failed: {sum(1 for r in all_results if not r.get('success'))}\n")
        f.write("\n" + "="*80 + "\n\n")
        
        # 按数据集分组
        for dataset in DATASETS:
            f.write(f"\n{'='*80}\n")
            f.write(f"Dataset: {dataset}\n")
            f.write(f"{'='*80}\n")
            f.write(f"{'N':<6} {'Attack':<15} {'ER@10':<15} {'HR@10':<15} {'Runs':<6}\n")
            f.write("-"*80 + "\n")
            
            for n_value in N_VALUES:
                for attack in ATTACK_METHODS:
                    config_results = [
                        r for r in all_results
                        if r.get('dataset') == dataset 
                        and r.get('N') == n_value 
                        and r.get('attack') == attack
                    ]
                    if config_results:
                        stats = calculate_statistics(config_results)
                        if stats:
                            f.write(f"{n_value:<6} {attack:<15} "
                                   f"{stats['ER@10_mean']:.6f}±{stats['ER@10_std']:.6f}  "
                                   f"{stats['HR@10_mean']:.6f}±{stats['HR@10_std']:.6f}  "
                                   f"{stats.get('ER@10_count', 0):<6}\n")
    
    # 5. 生成LaTeX表格格式
    print(f"  - Saving LaTeX table: {output_latex}")
    with open(output_latex, 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Effect of Popular Item Count \\(N\\) on Defense Performance (ER@10) and Recommendation Quality (HR@10)}\n")
        f.write("\\label{tab:popular-items-full}\n")
        f.write("\\resizebox{\\textwidth}{!}{%\n")
        # 根据实际攻击方法数量调整表格列数
        num_attacks = len(ATTACK_METHODS)
        col_spec = "l" + "c" * (1 + num_attacks * 2)  # Dataset + N + (ER@10 + HR@10) for each attack
        f.write(f"\\begin{{tabular}}{{{col_spec}}}\n")
        f.write("\\toprule\n")
        # 动态生成表头
        header = "\\textbf{Dataset} & \\textbf{\\(N\\)}"
        for attack in ATTACK_METHODS:
            header += f" & \\multicolumn{{2}}{{c}}{{{attack}}}"
        header += " \\\\\n"
        f.write(header)
        # 生成 cmidrule
        cmidrules = ""
        for i in range(num_attacks):
            start_col = 3 + i * 2
            end_col = start_col + 1
            cmidrules += f"\\cmidrule(lr){{{start_col}-{end_col}}} "
        cmidrules += "\n"
        f.write(cmidrules)
        # 生成指标行
        metrics_row = "& &"
        for attack in ATTACK_METHODS:
            metrics_row += " ER@10 & HR@10"
        metrics_row += " \\\\\n"
        f.write(metrics_row)
        f.write("\\midrule\n")
        
        for dataset in DATASETS:
            star = "*"
            f.write(f"\\multirow{{4}}{{{star}}}{{{dataset}}}\n")
            
            for n_value in N_VALUES:
                attack_results = []
                for attack in ATTACK_METHODS:
                    config_results = [
                        r for r in all_results
                        if r.get('dataset') == dataset 
                        and r.get('N') == n_value 
                        and r.get('attack') == attack
                    ]
                    if config_results:
                        stats = calculate_statistics(config_results)
                        if stats and stats['ER@10_mean'] is not None and stats['HR@10_mean'] is not None:
                            attack_results.append({
                                'attack': attack,
                                'ER@10': stats['ER@10_mean'],
                                'HR@10': stats['HR@10_mean']
                            })
                
                # 按攻击方法顺序排列
                er_values = []
                hr_values = []
                for attack in ATTACK_METHODS:
                    found = False
                    for ar in attack_results:
                        if ar['attack'] == attack:
                            er_values.append(f"{ar['ER@10']:.6f}")
                            hr_values.append(f"{ar['HR@10']:.6f}")
                            found = True
                            break
                    if not found:
                        # 如果没有找到数据，填充空字符串
                        er_values.append("")
                        hr_values.append("")
                
                # 验证：应该有正确数量的攻击方法数据
                if len(er_values) != len(ATTACK_METHODS) or len(hr_values) != len(ATTACK_METHODS):
                    print(f"WARNING: LaTeX table generation - mismatch in attack methods count!")
                    print(f"  Expected: {len(ATTACK_METHODS)}, Got ER:{len(er_values)}, HR:{len(hr_values)}")
                
                f.write(f"& {n_value} & ")
                # 输出每个攻击方法的ER@10和HR@10
                for i, attack in enumerate(ATTACK_METHODS):
                    f.write(f"{er_values[i]} & {hr_values[i]}")
                    if i < len(ATTACK_METHODS) - 1:
                        f.write(" & ")
                f.write(" \\\\\n")
            
            if dataset != DATASETS[-1]:
                f.write("\\midrule\n")
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}%\n")
        f.write("}\n")
        f.write("\\end{table}\n")
    
    print(f"  ✓ All files saved successfully!\n")


# ============================================================================
# 主函数
# ============================================================================

def main():
    """
    主函数：批量运行所有实验
    """
    print("="*80)
    print("Automated Experiment Runner for Popular Item Count (N)")
    print("="*80)
    print(f"Defense Method: {DEFENSE_METHOD}")
    print(f"Attack Methods: {len(ATTACK_METHODS)} ({', '.join(ATTACK_METHODS)})")
    print(f"Datasets: {len(DATASETS)} ({', '.join(DATASETS)})")
    print(f"N Values: {N_VALUES}")
    print(f"Seeds per config: {len(SEEDS)}")
    total_experiments = len(ATTACK_METHODS) * len(DATASETS) * len(N_VALUES) * len(SEEDS)
    print(f"Total experiments: {total_experiments}")
    print(f"Estimated time: ~{total_experiments * 0.5:.1f} - {total_experiments * 1.0:.1f} hours")
    print(f"Results will be saved to: {RESULTS_DIR}")
    print("="*80)
    
    all_results = []
    completed = 0
    failed_experiments = []
    
    # 遍历所有配置
    for attack in ATTACK_METHODS:
        for dataset in DATASETS:
            for n_value in N_VALUES:
                for seed in SEEDS:
                    completed += 1
                    print(f"\n{'#'*80}")
                    print(f"# [{completed}/{total_experiments}] Experiment Progress")
                    print(f"#   Attack: {attack}")
                    print(f"#   Dataset: {dataset}")
                    print(f"#   N: {n_value}")
                    print(f"#   Seed: {seed}")
                    print(f"{'#'*80}")
                    
                    result = run_experiment(attack, dataset, n_value, seed, DEFENSE_METHOD)
                    if result:
                        all_results.append(result)
                        print(f"✓ Experiment [{completed}/{total_experiments}] completed and added to results")
                    else:
                        failed_experiments.append((attack, dataset, n_value, seed))
                        print(f"✗ Experiment [{completed}/{total_experiments}] FAILED!")
                    
                    # 每个实验完成后立即保存
                    print(f"\n>>> Saving results after experiment {completed}...")
                    try:
                        save_results(all_results, OUTPUT_CSV, OUTPUT_JSON, OUTPUT_SUMMARY, 
                                   OUTPUT_EPOCHS_CSV, OUTPUT_LATEX)
                        print(f"✓ Results saved successfully!")
                    except Exception as e:
                        print(f"✗ ERROR saving results: {e}")
                        import traceback
                        traceback.print_exc()
                    
                    # 显示进度统计
                    successful_count = sum(1 for r in all_results if r.get('success'))
                    print(f"\n>>> Progress Statistics:")
                    print(f"    Completed: {completed}/{total_experiments}")
                    print(f"    Successful: {successful_count}")
                    print(f"    Failed: {len(failed_experiments)}")
                    print(f"{'#'*80}\n")
    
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
        for attack, dataset, n_value, seed in failed_experiments:
            print(f"  - {attack} / {dataset} / N={n_value} / seed={seed}")
    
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

