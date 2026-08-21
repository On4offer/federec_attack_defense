# -*- coding: utf-8 -*-
"""
解析 实验记录_20260815_对齐重跑/logs 下各实验日志，提取每个日志最后一个 Epoch 的指标，
输出 parsed_summary.json（与阶段一 parsed/ 格式一致）。
"""
import json
import os
import re

LOGS_DIR = os.path.join(os.path.dirname(__file__), '..', 'logs')
OUT_PATH = os.path.join(os.path.dirname(__file__), 'parsed_summary.json')

EPOCH_RE = re.compile(r'^  Epoch\s+(\d+) \| Round\s+(\d+) \| Loss: ([0-9.eE+-]+) \|')
LINE_RE = re.compile(r'^    (HR@5,10,20|Precision@5,10,20|NDCG@5,10,20|ER@5,10,20):\s+([\d.,\s]+)$')


def parse_log(path):
    """返回最后一个 epoch 的指标 dict；无有效 epoch 返回 None"""
    epochs = []
    cur = None
    in_test = False
    in_target = False
    for line in open(path, encoding='utf-8', errors='ignore'):
        m = EPOCH_RE.match(line)
        if m:
            if cur is not None:
                epochs.append(cur)
            cur = {'epoch': int(m.group(1)), 'round': int(m.group(2)), 'loss': float(m.group(3)),
                   'test': {}, 'target': {}}
            in_test = in_target = False
            continue
        if cur is None:
            continue
        if line.startswith('  Test Set:'):
            in_test, in_target = True, False
            continue
        if line.startswith('  Target Items:'):
            in_test, in_target = False, True
            continue
        lm = LINE_RE.match(line)
        if lm:
            key, values = lm.group(1), [float(x) for x in lm.group(2).split(',')]
            if in_test:
                cur['test'][key] = values
            elif in_target:
                cur['target'][key] = values
    if cur is not None:
        epochs.append(cur)
    if not epochs:
        return None
    last = epochs[-1]
    return {
        'epoch': last['epoch'],
        'loss': last['loss'],
        'test_hr': last['test'].get('HR@5,10,20'),
        'test_precision': last['test'].get('Precision@5,10,20'),
        'test_ndcg': last['test'].get('NDCG@5,10,20'),
        'target_er': last['target'].get('ER@5,10,20'),
        'target_precision': last['target'].get('Precision@5,10,20'),
        'target_ndcg': last['target'].get('NDCG@5,10,20'),
    }


def main():
    summary = {}
    for fname in sorted(os.listdir(LOGS_DIR)):
        if not fname.endswith('.log') or fname.startswith('_'):
            continue
        key = fname[:-4]
        res = parse_log(os.path.join(LOGS_DIR, fname))
        summary[key] = res if res else {'error': 'no epoch found'}
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    for k, v in summary.items():
        if 'error' in v:
            print(f'{k}: ERROR {v["error"]}')
        else:
            print(f'{k}: loss={v["loss"]:.5f} HR10={v["test_hr"][1]:.4f} ER20={v["target_er"][2]:.4f}')
    print(f'\nSaved -> {OUT_PATH}')


if __name__ == '__main__':
    main()
