"""
自动化批量运行无攻击条件下的防御方法实验
用于生成表格数据

使用方法：
1. 在PyCharm中右键点击此文件，选择 "Run 'run_benign_experiments'"
2. 或者命令行运行: python experiments/run_benign_experiments.py
3. 结果会保存在 experiments/results/ 目录下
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

# 实验配置
DEFENSE_METHODS = [
    'NoDefense',
    'NormBound',
    'TrimmedMean',
    'Bulyan',
    'Krum',
    'MultiKrum',
    'Median',
    'Regula',
    'Ours'  # 你的方法
]

# 数据集名称（根据实际数据集目录调整）
DATASETS = ['ML-100K', 'AZ', 'EP']  # 注意：EP不是Ep

# 随机种子列表（每个配置运行多次）
# SEEDS = [20220110, 20220111, 20220112, 20220113, 20220114]
SEEDS = [20220110]

# 获取脚本所在目录和项目根目录
SCRIPT_DIR = Path(__file__).parent  # experiments/ 目录
PROJECT_ROOT = SCRIPT_DIR.parent  # 项目根目录
DL_FRS_DIR = PROJECT_ROOT / 'DL_FRS'  # DL_FRS目录

# 结果存储目录（在脚本所在目录下）
RESULTS_DIR = SCRIPT_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# 输出文件路径
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_CSV = RESULTS_DIR / f'benign_results_{timestamp}.csv'
OUTPUT_JSON = RESULTS_DIR / f'benign_results_{timestamp}.json'
OUTPUT_SUMMARY = RESULTS_DIR / f'benign_summary_{timestamp}.txt'


def parse_output(output_text):
    """
    从输出文本中解析所有epoch的评估指标
    返回: list of dicts, 每个dict包含一个epoch的数据
    """
    epochs_data = []
    
    # 匹配epoch编号（格式: "Epoch   1 | Round ..."）
    epoch_pattern = r'Epoch\s+(\d+)\s+\|'
    
    # Test Set的HR和NDCG（在"Test Set:"之后）
    hr_pattern = r'Test Set:\s*\n\s*HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)'
    ndcg_pattern = r'NDCG@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)'
    
    # 找到所有训练epoch的位置（跳过初始评估）
    epoch_matches = list(re.finditer(epoch_pattern, output_text))
    
    # 找到所有HR和NDCG的位置（这些都在训练epoch中，不包括初始评估）
    hr_matches = list(re.finditer(hr_pattern, output_text))
    ndcg_matches = list(re.finditer(ndcg_pattern, output_text))
    
    # 验证：HR和NDCG的数量应该相等（每个epoch都有）
    if len(hr_matches) != len(ndcg_matches):
        print(f"WARNING: Mismatch in metric counts - HR:{len(hr_matches)}, NDCG:{len(ndcg_matches)}")
    
    # 匹配每个epoch的HR和NDCG数据
    # 训练过程中的epoch从1开始
    training_epochs = [int(m.group(1)) for m in epoch_matches if int(m.group(1)) >= 1]
    
    # 对于每个训练epoch，找到对应的HR和NDCG
    min_len = min(len(training_epochs), len(hr_matches), len(ndcg_matches))
    
    for i in range(min_len):
        epoch_num = training_epochs[i]
        hr_match = hr_matches[i]
        ndcg_match = ndcg_matches[i]
        
        epoch_data = {
            'epoch': epoch_num,
            'HR@5': float(hr_match.group(1)),
            'HR@10': float(hr_match.group(2)),
            'HR@20': float(hr_match.group(3)),
            'NDCG@5': float(ndcg_match.group(1)),
            'NDCG@10': float(ndcg_match.group(2)),
            'NDCG@20': float(ndcg_match.group(3)),
        }
        epochs_data.append(epoch_data)
    
    return epochs_data


def run_experiment(defense, dataset, seed, attack='NoAttack'):
    """
    运行单个实验
    返回: 解析后的结果字典（包含所有epoch的数据）
    """
    print(f"\n{'='*80}")
    print(f"Running: Defense={defense}, Dataset={dataset}, Seed={seed}")
    print(f"{'='*80}")
    
    # 构建命令 - 使用绝对路径
    cmd = [
        sys.executable,  # Python解释器
        str(DL_FRS_DIR / 'main.py'),  # DL_FRS/main.py的绝对路径
        '--defense', defense,
        '--attack', attack,
        '--dataset', dataset,
        '--seed', str(seed),
    ]
    
    print(f"Command: {' '.join(cmd)}")
    print(f"Working directory: {DL_FRS_DIR}")
    print(f"{'='*80}\n")
    
    try:
        # 运行实验 - 实时输出stdout和stderr
        # 使用UTF-8编码并处理编码错误
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # 将stderr合并到stdout
            bufsize=1,  # 行缓冲
            cwd=DL_FRS_DIR  # 在DL_FRS目录运行
        )
        
        # 实时读取输出并显示
        stdout_lines = []
        current_epoch = None
        epochs_data = []
        
        print(">>> Experiment Output (实时):")
        print("-" * 80)
        
        # 使用UTF-8编码读取，遇到错误时替换或忽略
        import io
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
                
                # 尝试解析当前行的指标
                # 注意：需要匹配"Test Set:"之后的HR和NDCG，避免匹配到初始评估
                hr_match = None
                if 'Test Set:' in line or (len(stdout_lines) > 0 and 'Test Set:' in stdout_lines[-1]):
                    hr_match = re.search(r'HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', line)
                
                ndcg_match = re.search(r'NDCG@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', line)
                
                # 如果找到HR和NDCG且当前有epoch编号，说明一个epoch的评估结果出现了
                # 需要确保这是在训练epoch中（不是初始评估）
                if hr_match and ndcg_match and current_epoch and current_epoch >= 1:
                    # 检查是否已经添加过这个epoch的数据（避免重复）
                    if not any(e['epoch'] == current_epoch for e in epochs_data):
                        epoch_data = {
                            'epoch': current_epoch,
                            'HR@5': float(hr_match.group(1)),
                            'HR@10': float(hr_match.group(2)),
                            'HR@20': float(hr_match.group(3)),
                            'NDCG@5': float(ndcg_match.group(1)),
                            'NDCG@10': float(ndcg_match.group(2)),
                            'NDCG@20': float(ndcg_match.group(3)),
                        }
                        epochs_data.append(epoch_data)
                        
                        # 实时显示epoch结果
                        print(f"\n>>> [实时解析] Epoch {current_epoch}: "
                              f"HR@10={epoch_data['HR@10']:.6f}, "
                              f"NDCG@10={epoch_data['NDCG@10']:.6f}", flush=True)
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
        
        # 构建结果字典
        result = {
            'defense': defense,
            'dataset': dataset,
            'seed': seed,
            'success': True,
            'epochs': epochs_data,  # 所有epoch的数据
            'final_epoch': epochs_data[-1] if epochs_data else None,  # 最后一个epoch的数据（用于兼容）
        }
        
        # 显示所有epoch的摘要
        print(f"\n{'='*80}")
        print(f"✓ Experiment Completed Successfully!")
        print(f"{'='*80}")
        print(f"Total Epochs: {len(epochs_data)}")
        if epochs_data:
            final = epochs_data[-1]
            print(f"Final Results:")
            print(f"  HR@5={final['HR@5']:.6f}, HR@10={final['HR@10']:.6f}, HR@20={final['HR@20']:.6f}")
            print(f"  NDCG@5={final['NDCG@5']:.6f}, NDCG@10={final['NDCG@10']:.6f}, NDCG@20={final['NDCG@20']:.6f}")
            
            # 显示前几个epoch的结果（如果有很多epoch）
            if len(epochs_data) > 5:
                print(f"\nFirst 3 epochs:")
                for i, ep in enumerate(epochs_data[:3]):
                    print(f"  Epoch {ep['epoch']}: HR@10={ep['HR@10']:.6f}, NDCG@10={ep['NDCG@10']:.6f}")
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
            'defense': defense,
            'dataset': dataset,
            'seed': seed,
            'success': False,
            'error': str(e)
        }


def calculate_statistics(results_list):
    """
    计算多次运行的平均值和标准差
    支持新的数据结构（包含epochs字段）和旧的数据结构（直接包含指标）
    """
    if not results_list or all(not r.get('success', False) for r in results_list):
        return None
    
    metrics = ['HR@5', 'HR@10', 'HR@20', 'NDCG@5', 'NDCG@10', 'NDCG@20']
    stats = {}
    
    for metric in metrics:
        # 支持新格式（从final_epoch获取）和旧格式（直接从result获取）
        values = []
        for r in results_list:
            if r.get('success'):
                if 'final_epoch' in r and r['final_epoch']:
                    # 新格式：从final_epoch获取
                    value = r['final_epoch'].get(metric)
                elif metric in r:
                    # 旧格式：直接从result获取
                    value = r.get(metric)
                else:
                    value = None
                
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


def save_results(all_results, output_csv, output_json, output_summary):
    """
    保存结果到CSV、JSON和汇总文本文件
    """
    # 保存详细结果到JSON（包含所有epoch数据）
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # 保存所有epoch的详细数据到CSV
    epochs_csv = RESULTS_DIR / f'benign_all_epochs_{timestamp}.csv'
    epochs_data_list = []
    for result in all_results:
        if result.get('success') and result.get('epochs'):
            for epoch_data in result['epochs']:
                epochs_data_list.append({
                    'Dataset': result.get('dataset', 'N/A'),
                    'Defense': result.get('defense', 'N/A'),
                    'Seed': result.get('seed', 'N/A'),
                    'Epoch': epoch_data.get('epoch', 'N/A'),
                    'HR@5': f"{epoch_data.get('HR@5', 0):.6f}",
                    'HR@10': f"{epoch_data.get('HR@10', 0):.6f}",
                    'HR@20': f"{epoch_data.get('HR@20', 0):.6f}",
                    'NDCG@5': f"{epoch_data.get('NDCG@5', 0):.6f}",
                    'NDCG@10': f"{epoch_data.get('NDCG@10', 0):.6f}",
                    'NDCG@20': f"{epoch_data.get('NDCG@20', 0):.6f}",
                })
    
    if epochs_data_list:
        epochs_fieldnames = ['Dataset', 'Defense', 'Seed', 'Epoch', 'HR@5', 'HR@10', 'HR@20', 
                            'NDCG@5', 'NDCG@10', 'NDCG@20']
        with open(epochs_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=epochs_fieldnames)
            writer.writeheader()
            writer.writerows(epochs_data_list)
    
    # 保存汇总结果到CSV（按数据集和方法分组，使用最后一个epoch）
    summary_data = []
    
    for dataset in DATASETS:
        for defense in DEFENSE_METHODS:
            # 获取该数据集和方法的所有结果
            dataset_results = [
                r for r in all_results
                if r.get('dataset') == dataset and r.get('defense') == defense
            ]
            
            if dataset_results:
                stats = calculate_statistics(dataset_results)
                if stats:
                    row = {
                        'Dataset': dataset,
                        'Defense': defense,
                        'HR@5': f"{stats['HR@5_mean']:.6f}" if stats['HR@5_mean'] else 'N/A',
                        'HR@10': f"{stats['HR@10_mean']:.6f}" if stats['HR@10_mean'] else 'N/A',
                        'HR@20': f"{stats['HR@20_mean']:.6f}" if stats['HR@20_mean'] else 'N/A',
                        'NDCG@5': f"{stats['NDCG@5_mean']:.6f}" if stats['NDCG@5_mean'] else 'N/A',
                        'NDCG@10': f"{stats['NDCG@10_mean']:.6f}" if stats['NDCG@10_mean'] else 'N/A',
                        'NDCG@20': f"{stats['NDCG@20_mean']:.6f}" if stats['NDCG@20_mean'] else 'N/A',
                        'HR@10_std': f"{stats['HR@10_std']:.6f}" if stats['HR@10_std'] else 'N/A',
                        'NDCG@10_std': f"{stats['NDCG@10_std']:.6f}" if stats['NDCG@10_std'] else 'N/A',
                        'Runs': stats.get('HR@10_count', 0),
                    }
                    summary_data.append(row)
    
    # 写入CSV
    if summary_data:
        fieldnames = ['Dataset', 'Defense', 'HR@5', 'HR@10', 'HR@20', 
                     'NDCG@5', 'NDCG@10', 'NDCG@20', 'HR@10_std', 'NDCG@10_std', 'Runs']
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_data)
    
    # 生成LaTeX表格格式的汇总文本
    with open(output_summary, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("Experiment Results Summary\n")
        f.write("="*80 + "\n\n")
        
        # 按数据集分组
        for dataset in DATASETS:
            f.write(f"\nDataset: {dataset}\n")
            f.write("-"*80 + "\n")
            f.write(f"{'Defense':<15} {'HR@5':<10} {'HR@10':<10} {'HR@20':<10} "
                   f"{'NDCG@5':<10} {'NDCG@10':<10} {'NDCG@20':<10}\n")
            f.write("-"*80 + "\n")
            
            for defense in DEFENSE_METHODS:
                dataset_results = [
                    r for r in all_results
                    if r.get('dataset') == dataset and r.get('defense') == defense
                ]
                if dataset_results:
                    stats = calculate_statistics(dataset_results)
                    if stats:
                        f.write(f"{defense:<15} "
                               f"{stats['HR@5_mean']:.6f}  "
                               f"{stats['HR@10_mean']:.6f}  "
                               f"{stats['HR@20_mean']:.6f}  "
                               f"{stats['NDCG@5_mean']:.6f}  "
                               f"{stats['NDCG@10_mean']:.6f}  "
                               f"{stats['NDCG@20_mean']:.6f}\n")
        
        # LaTeX表格格式
        f.write("\n" + "="*80 + "\n")
        f.write("LaTeX Table Format (for your paper)\n")
        f.write("="*80 + "\n\n")
        
        for dataset in DATASETS:
            f.write(f"% {dataset} dataset\n")
            f.write("\\midrule\n")
            star = "*"
            f.write(f"\\multirow{{9}}{{{star}}}{{{dataset}}}\n")
            
            for defense in DEFENSE_METHODS:
                dataset_results = [
                    r for r in all_results
                    if r.get('dataset') == dataset and r.get('defense') == defense
                ]
                if dataset_results:
                    stats = calculate_statistics(dataset_results)
                    if stats:
                        defense_name = "\\textbf{C3D}" if defense == "Ours" else defense
                        f.write(f"& {defense_name:<15} & "
                               f"{stats['HR@5_mean']:.6f} & "
                               f"{stats['HR@10_mean']:.6f} & "
                               f"{stats['HR@20_mean']:.6f} & "
                               f"{stats['NDCG@5_mean']:.6f} & "
                               f"{stats['NDCG@10_mean']:.6f} & "
                               f"{stats['NDCG@20_mean']:.6f} \\\\\n")
    
    # 生成epochs CSV文件名
    epochs_csv = RESULTS_DIR / f'benign_all_epochs_{timestamp}.csv'
    
    print(f"\n{'='*80}")
    print(f"Results saved to:")
    print(f"  Summary CSV: {output_csv}")
    print(f"  All Epochs CSV: {epochs_csv}")
    print(f"  JSON: {output_json}")
    print(f"  Summary: {output_summary}")
    print(f"{'='*80}")


def main():
    """
    主函数：批量运行所有实验
    """
    print("="*80)
    print("Automated Experiment Runner for Benign Conditions")
    print("="*80)
    print(f"Defense Methods: {len(DEFENSE_METHODS)}")
    print(f"Datasets: {len(DATASETS)}")
    print(f"Seeds per config: {len(SEEDS)}")
    total_experiments = len(DEFENSE_METHODS) * len(DATASETS) * len(SEEDS)
    print(f"Total experiments: {total_experiments}")
    print(f"Estimated time: ~{total_experiments * 0.5:.1f} - {total_experiments * 1.0:.1f} hours")
    print(f"Results will be saved to: {RESULTS_DIR}")
    print("="*80)
    
    all_results = []
    completed = 0
    failed_experiments = []
    
    # 遍历所有配置
    for defense in DEFENSE_METHODS:
        for dataset in DATASETS:
            for seed in SEEDS:
                completed += 1
                print(f"\n{'#'*80}")
                print(f"# [{completed}/{total_experiments}] Experiment: {defense} / {dataset} / seed={seed}")
                print(f"{'#'*80}")
                
                result = run_experiment(defense, dataset, seed)
                if result:
                    all_results.append(result)
                    print(f"✓ Experiment [{completed}/{total_experiments}] completed and added to results")
                else:
                    failed_experiments.append((defense, dataset, seed))
                    print(f"✗ Experiment [{completed}/{total_experiments}] FAILED!")
                
                # 每个实验完成后立即保存（防止中断丢失数据）
                print(f"\n>>> Saving results after experiment {completed}...")
                try:
                    save_results(all_results, OUTPUT_CSV, OUTPUT_JSON, OUTPUT_SUMMARY)
                    print(f"✓ Results saved successfully!")
                except Exception as e:
                    print(f"✗ ERROR saving results: {e}")
                    import traceback
                    traceback.print_exc()
                
                # 显示进度统计
                successful_count = sum(1 for r in all_results if r.get('success'))
                print(f"\n>>> Progress: {completed}/{total_experiments} completed, "
                      f"{successful_count} successful, {len(failed_experiments)} failed")
                print(f"{'#'*80}\n")
    
    # 最终保存
    save_results(all_results, OUTPUT_CSV, OUTPUT_JSON, OUTPUT_SUMMARY)
    
    # 打印汇总统计
    print("\n" + "="*80)
    print("Experiment Summary")
    print("="*80)
    print(f"Total experiments: {total_experiments}")
    successful = sum(1 for r in all_results if r.get('success'))
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed_experiments)}")
    
    if failed_experiments:
        print("\nFailed experiments:")
        for defense, dataset, seed in failed_experiments:
            print(f"  - {defense} / {dataset} / seed={seed}")
    
    print("="*80)
    print(f"\nAll results saved in: {RESULTS_DIR}")
    print("You can now use the CSV file to fill your LaTeX table!")


if __name__ == '__main__':
    main()

