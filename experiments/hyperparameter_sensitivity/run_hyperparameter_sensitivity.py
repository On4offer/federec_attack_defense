"""
自动化批量运行超参数敏感性分析实验
用于生成表格数据：Hyperparameter Sensitivity Analysis (Single Variable)

实验设计：
- 防御方法：固定为 Ours
- 单变量分析：每次只改变一个超参数，其他参数保持默认值
- 测试的超参数：
  - sigma: [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
  - count_alpha: [0.00, 0.25, 0.50, 0.75, 1.00, 1.50]
  - ipe_mu: [0, 10, 25, 45, 65, 100]
  - uea_mu: [0, 10, 25, 45, 65, 100]
  - gamma: [0.1, 0.5, 1.0, 2.0, 5.0]
- 评估指标：ER@5, ER@10, HR@5, HR@10, NDCG@5, NDCG@10, FAR

使用方法：
1. 在PyCharm中右键点击此文件，选择 "Run 'run_hyperparameter_sensitivity'"
2. 或者命令行运行: python experiments/hyperparameter_sensitivity/run_hyperparameter_sensitivity.py
3. 结果会保存在 experiments/hyperparameter_sensitivity/results/ 目录下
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

# 超参数及其测试值
HYPERPARAMETERS = {
    'sigma': [0.01, 0.02, 0.05, 0.10, 0.20, 0.50],
    'count_alpha': [0.00, 0.25, 0.50, 0.75, 1.00, 1.50],
    'ipe_mu': [0, 10, 25, 45, 65, 100],
    'uea_mu': [0, 10, 25, 45, 65, 100],
    'gamma': [0.1, 0.5, 1.0, 2.0, 5.0],
}

# 默认参数值（当不测试某个参数时使用）
DEFAULT_PARAMS = {
    'sigma': 0.05,
    'count_alpha': 0.5,
    'ipe_mu': 45.0,
    'uea_mu': 45.0,
    'gamma': 1.0,
}

# 固定配置
DEFENSE_METHOD = 'Ours'
ATTACK_METHOD = 'PIECKUEA'  # 可以根据需要修改
DATASET = 'ML-100K'  # 可以根据需要修改
SEEDS = [20220110]  # 可以修改为多个种子

# ============================================================================
# 路径配置
# ============================================================================

# 获取脚本所在目录和项目根目录
SCRIPT_DIR = Path(__file__).parent  # experiments/hyperparameter_sensitivity/ 目录
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # 项目根目录
DL_FRS_DIR = PROJECT_ROOT / 'DL_FRS'  # DL_FRS目录

# 结果存储目录（在脚本所在目录下）
RESULTS_DIR = SCRIPT_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# 输出文件路径（使用时间戳）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_CSV = RESULTS_DIR / f'hyperparameter_sensitivity_summary_{timestamp}.csv'
OUTPUT_JSON = RESULTS_DIR / f'hyperparameter_sensitivity_all_data_{timestamp}.json'
OUTPUT_SUMMARY = RESULTS_DIR / f'hyperparameter_sensitivity_summary_{timestamp}.txt'
OUTPUT_EPOCHS_CSV = RESULTS_DIR / f'hyperparameter_sensitivity_all_epochs_{timestamp}.csv'
OUTPUT_LATEX = RESULTS_DIR / f'hyperparameter_sensitivity_latex_table_{timestamp}.tex'
OUTPUT_PARAMS_CSV = RESULTS_DIR / f'hyperparameter_sensitivity_all_params_{timestamp}.csv'  # 全量参数文件


# ============================================================================
# 数据解析函数
# ============================================================================

def parse_output(output_text):
    """
    从输出文本中解析所有epoch的评估指标和FAR
    返回: list of dicts, 每个dict包含一个epoch的数据
    """
    epochs_data = []
    
    # 匹配epoch编号（格式: "Epoch   1 | Round ..."）
    epoch_pattern = r'Epoch\s+(\d+)\s+\|'
    
    # Test Set的HR和NDCG（在"Test Set:"之后）
    hr_pattern = r'Test Set:\s*\n\s*HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)'
    # NDCG在HR和Precision之后
    ndcg_pattern = r'NDCG@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)'
    
    # Target Items的ER（在"Target Items:"之后）
    er_pattern = r'Target Items:\s*\n\s*ER@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)'
    
    # FAR (False Positive Rate) - 格式: "False Positive Rate:  x.xx%  (x/x)"
    far_pattern = r'False Positive Rate:\s+([\d.]+)%'
    
    # 找到所有训练epoch的位置（跳过初始评估）
    epoch_matches = list(re.finditer(epoch_pattern, output_text))
    
    # 找到所有指标的位置（这些都在训练epoch中，不包括初始评估）
    hr_matches = list(re.finditer(hr_pattern, output_text))
    ndcg_matches = list(re.finditer(ndcg_pattern, output_text))
    er_matches = list(re.finditer(er_pattern, output_text))
    
    # 验证：HR、NDCG、ER的数量应该相等（每个epoch都有）
    if len(hr_matches) != len(ndcg_matches) or len(hr_matches) != len(er_matches):
        print(f"WARNING: Mismatch in metric counts - HR:{len(hr_matches)}, NDCG:{len(ndcg_matches)}, ER:{len(er_matches)}")
    
    # 匹配每个epoch的数据
    # 训练过程中的epoch从1开始
    training_epochs = [int(m.group(1)) for m in epoch_matches if int(m.group(1)) >= 1]
    
    # 对于每个训练epoch，找到对应的指标
    min_len = min(len(training_epochs), len(hr_matches), len(ndcg_matches), len(er_matches))
    
    for i in range(min_len):
        epoch_num = training_epochs[i]
        hr_match = hr_matches[i]
        ndcg_match = ndcg_matches[i]
        er_match = er_matches[i]
        
        # 查找对应的FAR（可能在epoch块中，也可能没有）
        far_value = None
        # 在epoch块附近查找FAR
        epoch_start_pos = epoch_matches[i].start()
        # 查找下一个epoch或文件结束
        if i + 1 < len(epoch_matches):
            epoch_end_pos = epoch_matches[i + 1].start()
        else:
            epoch_end_pos = len(output_text)
        
        epoch_block = output_text[epoch_start_pos:epoch_end_pos]
        far_match = re.search(far_pattern, epoch_block)
        if far_match:
            far_value = float(far_match.group(1)) / 100.0  # 转换为小数
        
        epoch_data = {
            'epoch': epoch_num,
            'HR@5': float(hr_match.group(1)),
            'HR@10': float(hr_match.group(2)),
            'HR@20': float(hr_match.group(3)),
            'NDCG@5': float(ndcg_match.group(1)),
            'NDCG@10': float(ndcg_match.group(2)),
            'NDCG@20': float(ndcg_match.group(3)),
            'ER@5': float(er_match.group(1)),
            'ER@10': float(er_match.group(2)),
            'ER@20': float(er_match.group(3)),
            'FAR': far_value if far_value is not None else None,
        }
        epochs_data.append(epoch_data)
    
    return epochs_data


# ============================================================================
# 实验运行函数
# ============================================================================

def run_experiment(param_name, param_value, seed, defense='Ours', attack='PIECKUEA', dataset='ML-100K'):
    """
    运行单个实验
    返回: 解析后的结果字典
    """
    print(f"\n{'='*80}")
    print(f"Running Experiment:")
    print(f"  Parameter:     {param_name} = {param_value}")
    print(f"  Defense:        {defense}")
    print(f"  Attack:         {attack}")
    print(f"  Dataset:        {dataset}")
    print(f"  Seed:           {seed}")
    print(f"{'='*80}")
    
    # 构建命令，使用默认参数值，但覆盖当前测试的参数
    cmd = [
        sys.executable,
        str(DL_FRS_DIR / 'main.py'),
        '--defense', defense,
        '--attack', attack,
        '--dataset', dataset,
        '--seed', str(seed),
    ]
    
    # 添加所有参数（使用默认值或测试值）
    for pname, pvalue in DEFAULT_PARAMS.items():
        if pname == param_name:
            # 使用测试值
            cmd.extend([f'--{pname}', str(param_value)])
        else:
            # 使用默认值
            cmd.extend([f'--{pname}', str(pvalue)])
    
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
        
        print(">>> Experiment Output (实时):")
        print("-" * 80)
        
        decoder = io.TextIOWrapper(process.stdout, encoding='utf-8', errors='replace')
        
        try:
            for line in decoder:
                stdout_lines.append(line)
                print(line, end='', flush=True)
                
                # 尝试解析当前行的epoch信息
                epoch_match = re.search(r'Epoch\s+(\d+)', line)
                if epoch_match:
                    current_epoch = int(epoch_match.group(1))
                
                # 尝试解析当前行的指标（实时显示）
                # 注意：需要匹配"Target Items:"之后的ER，避免匹配到初始评估
                er_match = None
                if 'Target Items:' in line or (len(stdout_lines) > 0 and 'Target Items:' in stdout_lines[-1]):
                    er_match = re.search(r'ER@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', line)
                
                # 匹配HR（在"Test Set:"之后）
                hr_match = None
                if 'Test Set:' in line or (len(stdout_lines) > 0 and 'Test Set:' in stdout_lines[-1]):
                    hr_match = re.search(r'HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', line)
                
                # 匹配NDCG
                ndcg_match = re.search(r'NDCG@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', line)
                
                # 匹配FAR
                far_match = re.search(r'False Positive Rate:\s+([\d.]+)%', line)
                
                # 如果找到ER且当前有epoch编号，说明一个epoch的评估结果出现了
                # 需要确保这是在训练epoch中（不是初始评估）
                if er_match and current_epoch and current_epoch >= 1:
                    # 找到ER，说明一个epoch的评估结果出现了
                    # 需要找到对应的HR和NDCG（应该在ER之前的几行）
                    hr_value = None
                    ndcg_value = None
                    far_value = None
                    
                    # 往前查找最近的HR、NDCG和FAR（在同一个epoch块中）
                    for prev_line in reversed(stdout_lines[-50:]):  # 往前查找50行
                        # 查找HR（在"Test Set:"之后）
                        if 'Test Set:' in prev_line or hr_value:
                            hr_prev_match = re.search(r'HR@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', prev_line)
                            if hr_prev_match and hr_value is None:
                                hr_value = hr_prev_match
                        
                        # 查找NDCG
                        ndcg_prev_match = re.search(r'NDCG@5,10,20:\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)', prev_line)
                        if ndcg_prev_match and ndcg_value is None:
                            ndcg_value = ndcg_prev_match
                        
                        # 查找FAR
                        far_prev_match = re.search(r'False Positive Rate:\s+([\d.]+)%', prev_line)
                        if far_prev_match and far_value is None:
                            far_value = float(far_prev_match.group(1)) / 100.0
                    
                    # 如果当前行有HR或NDCG，也尝试匹配
                    if hr_match and hr_value is None:
                        hr_value = hr_match
                    if ndcg_match and ndcg_value is None:
                        ndcg_value = ndcg_match
                    if far_match and far_value is None:
                        far_value = float(far_match.group(1)) / 100.0
                    
                    if hr_value and ndcg_value:
                        # 检查是否已经添加过这个epoch的数据（避免重复）
                        if not any(e['epoch'] == current_epoch for e in epochs_data):
                            epoch_data = {
                                'epoch': current_epoch,
                                'HR@5': float(hr_value.group(1)),
                                'HR@10': float(hr_value.group(2)),
                                'HR@20': float(hr_value.group(3)),
                                'NDCG@5': float(ndcg_value.group(1)),
                                'NDCG@10': float(ndcg_value.group(2)),
                                'NDCG@20': float(ndcg_value.group(3)),
                                'ER@5': float(er_match.group(1)),
                                'ER@10': float(er_match.group(2)),
                                'ER@20': float(er_match.group(3)),
                                'FAR': far_value if far_value is not None else None,
                            }
                            epochs_data.append(epoch_data)
                            
                            # 实时显示epoch结果
                            far_str = f"{epoch_data['FAR']:.4f}" if epoch_data['FAR'] is not None else "N/A"
                            print(f"\n>>> [实时解析] Epoch {current_epoch}: "
                                  f"ER@10={epoch_data['ER@10']:.6f}, "
                                  f"HR@10={epoch_data['HR@10']:.6f}, "
                                  f"NDCG@10={epoch_data['NDCG@10']:.6f}, "
                                  f"FAR={far_str}", flush=True)
        finally:
            decoder.close()
        
        print("-" * 80)
        print(">>> Experiment Output End\n")
        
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
        
        # 构建结果字典（包含所有参数信息）
        result = {
            'parameter': param_name,
            'parameter_value': param_value,
            'defense': defense,
            'attack': attack,
            'dataset': dataset,
            'seed': seed,
            'success': True,
            'epochs': epochs_data,
            'final_epoch': epochs_data[-1] if epochs_data else None,
            # 记录所有参数值（用于全量参数文件）
            'all_params': {
                'sigma': param_value if param_name == 'sigma' else DEFAULT_PARAMS['sigma'],
                'count_alpha': param_value if param_name == 'count_alpha' else DEFAULT_PARAMS['count_alpha'],
                'ipe_mu': param_value if param_name == 'ipe_mu' else DEFAULT_PARAMS['ipe_mu'],
                'uea_mu': param_value if param_name == 'uea_mu' else DEFAULT_PARAMS['uea_mu'],
                'gamma': param_value if param_name == 'gamma' else DEFAULT_PARAMS['gamma'],
            }
        }
        
        # 显示所有epoch的摘要
        print(f"\n{'='*80}")
        print(f"✓ Experiment Completed Successfully!")
        print(f"{'='*80}")
        print(f"Total Epochs: {len(epochs_data)}")
        if epochs_data:
            final = epochs_data[-1]
            print(f"\nFinal Results (Epoch {final['epoch']}):")
            print(f"  ER@5={final['ER@5']:.6f}, ER@10={final['ER@10']:.6f}")
            print(f"  HR@5={final['HR@5']:.6f}, HR@10={final['HR@10']:.6f}")
            print(f"  NDCG@5={final['NDCG@5']:.6f}, NDCG@10={final['NDCG@10']:.6f}")
            print(f"  FAR={final['FAR']:.4f}" if final['FAR'] is not None else "  FAR=N/A")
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
            'parameter': param_name,
            'parameter_value': param_value,
            'defense': defense,
            'attack': attack,
            'dataset': dataset,
            'seed': seed,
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
    
    metrics = ['ER@5', 'ER@10', 'HR@5', 'HR@10', 'NDCG@5', 'NDCG@10', 'FAR']
    stats = {}
    
    for metric in metrics:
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

def save_results(all_results, output_csv, output_json, output_summary, output_epochs_csv, 
                output_latex, output_params_csv):
    """
    保存结果到多个文件：CSV、JSON、汇总文本、所有epoch数据、LaTeX表格、全量参数文件
    """
    print(f"\n>>> Saving results to files...")
    
    # 1. 保存详细结果到JSON（包含所有epoch数据和参数）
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
                    'Parameter': result['parameter'],
                    'ParameterValue': result['parameter_value'],
                    'Defense': result['defense'],
                    'Attack': result['attack'],
                    'Dataset': result['dataset'],
                    'Seed': result['seed'],
                    'Epoch': epoch_data['epoch'],
                    'ER@5': f"{epoch_data['ER@5']:.6f}",
                    'ER@10': f"{epoch_data['ER@10']:.6f}",
                    'HR@5': f"{epoch_data['HR@5']:.6f}",
                    'HR@10': f"{epoch_data['HR@10']:.6f}",
                    'NDCG@5': f"{epoch_data['NDCG@5']:.6f}",
                    'NDCG@10': f"{epoch_data['NDCG@10']:.6f}",
                    'FAR': f"{epoch_data['FAR']:.6f}" if epoch_data['FAR'] is not None else 'N/A',
                })
    
    if epochs_data_list:
        epochs_fieldnames = ['Parameter', 'ParameterValue', 'Defense', 'Attack', 'Dataset', 'Seed', 'Epoch',
                            'ER@5', 'ER@10', 'HR@5', 'HR@10', 'NDCG@5', 'NDCG@10', 'FAR']
        with open(output_epochs_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=epochs_fieldnames)
            writer.writeheader()
            writer.writerows(epochs_data_list)
    
    # 3. 保存全量参数文件（记录每个实验的所有参数值）
    print(f"  - Saving all params CSV: {output_params_csv}")
    params_data_list = []
    for result in all_results:
        if result.get('success'):
            # 获取所有参数值
            all_params = result.get('all_params', {})
            params_row = {
                'Parameter': result.get('parameter', 'N/A'),
                'ParameterValue': result.get('parameter_value', 'N/A'),
                'Defense': result.get('defense', 'N/A'),
                'Attack': result.get('attack', 'N/A'),
                'Dataset': result.get('dataset', 'N/A'),
                'Seed': result.get('seed', 'N/A'),
                'sigma': f"{all_params.get('sigma', DEFAULT_PARAMS['sigma']):.6f}" if isinstance(all_params.get('sigma'), (int, float)) else str(all_params.get('sigma', 'N/A')),
                'count_alpha': f"{all_params.get('count_alpha', DEFAULT_PARAMS['count_alpha']):.6f}" if isinstance(all_params.get('count_alpha'), (int, float)) else str(all_params.get('count_alpha', 'N/A')),
                'ipe_mu': f"{all_params.get('ipe_mu', DEFAULT_PARAMS['ipe_mu']):.6f}" if isinstance(all_params.get('ipe_mu'), (int, float)) else str(all_params.get('ipe_mu', 'N/A')),
                'uea_mu': f"{all_params.get('uea_mu', DEFAULT_PARAMS['uea_mu']):.6f}" if isinstance(all_params.get('uea_mu'), (int, float)) else str(all_params.get('uea_mu', 'N/A')),
                'gamma': f"{all_params.get('gamma', DEFAULT_PARAMS['gamma']):.6f}" if isinstance(all_params.get('gamma'), (int, float)) else str(all_params.get('gamma', 'N/A')),
            }
            # 添加最终结果
            if result.get('final_epoch'):
                final = result['final_epoch']
                params_row.update({
                    'ER@5': f"{final.get('ER@5', 0):.6f}",
                    'ER@10': f"{final.get('ER@10', 0):.6f}",
                    'HR@5': f"{final.get('HR@5', 0):.6f}",
                    'HR@10': f"{final.get('HR@10', 0):.6f}",
                    'NDCG@5': f"{final.get('NDCG@5', 0):.6f}",
                    'NDCG@10': f"{final.get('NDCG@10', 0):.6f}",
                    'FAR': f"{final.get('FAR', 0):.6f}" if final.get('FAR') is not None else 'N/A',
                })
            else:
                # 如果没有final_epoch，填充N/A
                params_row.update({
                    'ER@5': 'N/A',
                    'ER@10': 'N/A',
                    'HR@5': 'N/A',
                    'HR@10': 'N/A',
                    'NDCG@5': 'N/A',
                    'NDCG@10': 'N/A',
                    'FAR': 'N/A',
                })
            params_data_list.append(params_row)
    
    if params_data_list:
        params_fieldnames = ['Parameter', 'ParameterValue', 'Defense', 'Attack', 'Dataset', 'Seed',
                           'sigma', 'count_alpha', 'ipe_mu', 'uea_mu', 'gamma',
                           'ER@5', 'ER@10', 'HR@5', 'HR@10', 'NDCG@5', 'NDCG@10', 'FAR']
        with open(output_params_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=params_fieldnames)
            writer.writeheader()
            writer.writerows(params_data_list)
    
    # 4. 保存汇总结果到CSV（按参数和参数值分组）
    print(f"  - Saving summary CSV: {output_csv}")
    summary_data = []
    
    for param_name, param_values in HYPERPARAMETERS.items():
        for param_value in param_values:
            # 获取该配置的所有结果
            config_results = [
                r for r in all_results
                if r.get('parameter') == param_name 
                and r.get('parameter_value') == param_value
            ]
            
            if config_results:
                stats = calculate_statistics(config_results)
                if stats:
                    row = {
                        'Parameter': param_name,
                        'Value': param_value,
                        'ER@5_mean': f"{stats['ER@5_mean']:.6f}" if stats['ER@5_mean'] is not None else 'N/A',
                        'ER@10_mean': f"{stats['ER@10_mean']:.6f}" if stats['ER@10_mean'] is not None else 'N/A',
                        'HR@5_mean': f"{stats['HR@5_mean']:.6f}" if stats['HR@5_mean'] is not None else 'N/A',
                        'HR@10_mean': f"{stats['HR@10_mean']:.6f}" if stats['HR@10_mean'] is not None else 'N/A',
                        'NDCG@5_mean': f"{stats['NDCG@5_mean']:.6f}" if stats['NDCG@5_mean'] is not None else 'N/A',
                        'NDCG@10_mean': f"{stats['NDCG@10_mean']:.6f}" if stats['NDCG@10_mean'] is not None else 'N/A',
                        'FAR_mean': f"{stats['FAR_mean']:.6f}" if stats['FAR_mean'] is not None else 'N/A',
                        'Runs': stats.get('ER@10_count', 0),
                    }
                    summary_data.append(row)
    
    # 写入CSV
    if summary_data:
        fieldnames = ['Parameter', 'Value', 'ER@5_mean', 'ER@10_mean', 'HR@5_mean', 'HR@10_mean',
                     'NDCG@5_mean', 'NDCG@10_mean', 'FAR_mean', 'Runs']
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_data)
    
    # 5. 生成人类可读的汇总文本
    print(f"  - Saving summary text: {output_summary}")
    with open(output_summary, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("Hyperparameter Sensitivity Analysis Results Summary\n")
        f.write("="*80 + "\n\n")
        f.write(f"Experiment Configuration:\n")
        f.write(f"  Defense Method: {DEFENSE_METHOD}\n")
        f.write(f"  Attack Method: {ATTACK_METHOD}\n")
        f.write(f"  Dataset: {DATASET}\n")
        f.write(f"  Seeds: {SEEDS}\n")
        f.write(f"  Total Experiments: {len(all_results)}\n")
        f.write(f"  Successful: {sum(1 for r in all_results if r.get('success'))}\n")
        f.write(f"  Failed: {sum(1 for r in all_results if not r.get('success'))}\n")
        f.write("\n" + "="*80 + "\n\n")
        
        # 按参数分组
        for param_name, param_values in HYPERPARAMETERS.items():
            f.write(f"\n{'='*80}\n")
            f.write(f"Parameter: {param_name}\n")
            f.write(f"{'='*80}\n")
            f.write(f"{'Value':<12} {'ER@5':<12} {'ER@10':<12} {'HR@5':<12} {'HR@10':<12} "
                   f"{'NDCG@5':<12} {'NDCG@10':<12} {'FAR':<12}\n")
            f.write("-"*80 + "\n")
            
            for param_value in param_values:
                config_results = [
                    r for r in all_results
                    if r.get('parameter') == param_name 
                    and r.get('parameter_value') == param_value
                ]
                if config_results:
                    stats = calculate_statistics(config_results)
                    if stats:
                        f.write(f"{param_value:<12.4f} ")
                        for metric in ['ER@5', 'ER@10', 'HR@5', 'HR@10', 'NDCG@5', 'NDCG@10', 'FAR']:
                            mean = stats.get(f'{metric}_mean')
                            if mean is not None:
                                f.write(f"{mean:.6f}  ")
                            else:
                                f.write(f"{'N/A':<12} ")
                        f.write("\n")
    
    # 6. 生成LaTeX表格格式
    print(f"  - Saving LaTeX table: {output_latex}")
    with open(output_latex, 'w', encoding='utf-8') as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Hyperparameter Sensitivity Analysis (Single Variable)}\n")
        f.write("\\label{tab:hyperparameter-sensitivity}\n")
        f.write("\\resizebox{\\textwidth}{!}{%\n")
        f.write("\\begin{tabular}{lccccccccc}\n")
        f.write("\\toprule\n")
        f.write("Parameter & Value & ER@5 & ER@10 & HR@5 & HR@10 & NDCG@5 & NDCG@10 & FAR \\\\\n")
        f.write("\\midrule\n")
        
        for param_name, param_values in HYPERPARAMETERS.items():
            star = "*"
            f.write(f"\\multirow{{{len(param_values)}}}{{{star}}}{{{param_name}}}\n")
            
            for param_value in param_values:
                config_results = [
                    r for r in all_results
                    if r.get('parameter') == param_name 
                    and r.get('parameter_value') == param_value
                ]
                if config_results:
                    stats = calculate_statistics(config_results)
                    if stats:
                        # 根据参数类型格式化值
                        if isinstance(param_value, float) and param_value.is_integer():
                            param_str = f"{int(param_value)}"
                        elif isinstance(param_value, float):
                            param_str = f"{param_value:.2f}"
                        else:
                            param_str = str(param_value)
                        
                        f.write(f"& {param_str} & ")
                        # 输出所有指标
                        metrics = ['ER@5', 'ER@10', 'HR@5', 'HR@10', 'NDCG@5', 'NDCG@10', 'FAR']
                        metric_values = []
                        for metric in metrics:
                            mean = stats.get(f'{metric}_mean')
                            if mean is not None:
                                metric_values.append(f"{mean:.6f}")
                            else:
                                metric_values.append("")
                        
                        f.write(" & ".join(metric_values))
                        f.write(" \\\\\n")
            
            if param_name != list(HYPERPARAMETERS.keys())[-1]:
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
    print("Automated Experiment Runner for Hyperparameter Sensitivity Analysis")
    print("="*80)
    print(f"Defense Method: {DEFENSE_METHOD}")
    print(f"Attack Method: {ATTACK_METHOD}")
    print(f"Dataset: {DATASET}")
    print(f"Seeds per config: {len(SEEDS)}")
    
    # 计算总实验数
    total_experiments = sum(len(values) for values in HYPERPARAMETERS.values()) * len(SEEDS)
    print(f"Total experiments: {total_experiments}")
    print(f"Estimated time: ~{total_experiments * 0.5:.1f} - {total_experiments * 1.0:.1f} hours")
    print(f"Results will be saved to: {RESULTS_DIR}")
    print("="*80)
    
    all_results = []
    completed = 0
    failed_experiments = []
    
    # 遍历所有配置
    for param_name, param_values in HYPERPARAMETERS.items():
        for param_value in param_values:
            for seed in SEEDS:
                completed += 1
                print(f"\n{'#'*80}")
                print(f"# [{completed}/{total_experiments}] Experiment Progress")
                print(f"#   Parameter: {param_name} = {param_value}")
                print(f"#   Seed: {seed}")
                print(f"{'#'*80}")
                
                result = run_experiment(param_name, param_value, seed, DEFENSE_METHOD, ATTACK_METHOD, DATASET)
                if result:
                    all_results.append(result)
                    print(f"✓ Experiment [{completed}/{total_experiments}] completed and added to results")
                else:
                    failed_experiments.append((param_name, param_value, seed))
                    print(f"✗ Experiment [{completed}/{total_experiments}] FAILED!")
                
                # 每个实验完成后立即保存
                print(f"\n>>> Saving results after experiment {completed}...")
                try:
                    save_results(all_results, OUTPUT_CSV, OUTPUT_JSON, OUTPUT_SUMMARY, 
                               OUTPUT_EPOCHS_CSV, OUTPUT_LATEX, OUTPUT_PARAMS_CSV)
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
                 OUTPUT_EPOCHS_CSV, OUTPUT_LATEX, OUTPUT_PARAMS_CSV)
    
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
        for param_name, param_value, seed in failed_experiments:
            print(f"  - {param_name}={param_value} / seed={seed}")
    
    print("="*80)
    print(f"\nAll results saved in: {RESULTS_DIR}")
    print("\nGenerated Files:")
    print(f"  1. Summary CSV:        {OUTPUT_CSV.name}")
    print(f"  2. All Data JSON:      {OUTPUT_JSON.name}")
    print(f"  3. Summary Text:        {OUTPUT_SUMMARY.name}")
    print(f"  4. All Epochs CSV:     {OUTPUT_EPOCHS_CSV.name}")
    print(f"  5. LaTeX Table:        {OUTPUT_LATEX.name}")
    print(f"  6. All Params CSV:     {OUTPUT_PARAMS_CSV.name}  <-- 全量参数文件")
    print("\nYou can now use these files to fill your paper!")


if __name__ == '__main__':
    main()

