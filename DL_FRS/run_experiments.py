# -*- coding: utf-8 -*-
"""
DL_FRS 下一阶段实验运行器
按实验矩阵依次运行 main.py，将完整 stdout+stderr 写入日志文件。
用法: python run_experiments.py
"""
import os
import subprocess
import sys
import time

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "下一阶段工作文档", "实验记录_20260814")
os.makedirs(LOG_DIR, exist_ok=True)

# 实验矩阵: (日志文件名, main.py 参数列表)
EXPERIMENTS = [
    # 检测层（良性/受攻击）+ 检测-防御闭环
    ("08_NoAttack_NoDefense_detection", ["--dataset", "ML-100K", "--epochs", "5", "--defense", "NoDefense", "--attack", "NoAttack", "--enable_detection"]),
    ("09_Spattack_NoDefense_detection", ["--dataset", "ML-100K", "--epochs", "5", "--defense", "NoDefense", "--attack", "Spattack", "--enable_detection"]),
    ("11_Spattack_Ours_detection", ["--dataset", "ML-100K", "--epochs", "5", "--defense", "Ours", "--attack", "Spattack", "--enable_detection"]),
    ("12_PoisonFRS_Ours_detection", ["--dataset", "ML-100K", "--epochs", "5", "--defense", "Ours", "--attack", "PoisonFRS", "--enable_detection"]),
]


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    summary = []
    # 优先使用 GPU（parse.py 在 cuda 可用时默认 --device cuda）
    try:
        import torch as _torch
        device_arg = ["--device", "cuda"] if _torch.cuda.is_available() else ["--device", "cpu"]
    except Exception:
        device_arg = ["--device", "cpu"]
    print(f"Device: {device_arg[1]}")
    for name, args_list in EXPERIMENTS:
        log_path = os.path.join(LOG_DIR, name + ".log")
        cmd = [sys.executable, "main.py"] + args_list + device_arg
        print(f"\n===== {name} =====")
        t0 = time.time()
        r = subprocess.run(cmd, cwd=base, capture_output=True, text=True, encoding="utf-8", errors="replace")
        elapsed = time.time() - t0
        output = r.stdout + "\n" + r.stderr
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(output)
        status = "OK" if r.returncode == 0 else f"FAIL({r.returncode})"
        summary.append((name, status, f"{elapsed:.1f}s", log_path))
        print(f"  -> {status} | {elapsed:.1f}s | {log_path}")
        if r.returncode != 0:
            print(output[-2000:])

    print("\n===== 汇总 =====")
    for name, status, dur, log in summary:
        print(f"  {name}: {status} | {dur}")


if __name__ == "__main__":
    main()
