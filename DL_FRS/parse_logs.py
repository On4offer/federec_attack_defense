# -*- coding: utf-8 -*-
"""解析 实验记录_20260814 下的日志，提取各实验最终 epoch 指标与检测结果。"""
import os, re, json

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "下一阶段工作文档", "实验记录_20260814")

def parse_log(path):
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    cfg = {}
    for m in re.finditer(r"^  (Defense Method|Attack Method|Dataset|Device|Epochs|Batch Size|Embedding Dim|Layers|Malicious Clients):\s+(.+)$", txt, re.M):
        cfg[m.group(1)] = m.group(2).strip()

    # 所有 epoch 块
    epochs = []
    for block in re.finditer(r"Epoch\s+(\d+)\s+\|.*?Loss:\s*([\d.]+).*?(?=\n  Test Set:)", txt, re.S):
        ep = int(block.group(1))
        loss = float(block.group(2))
        seg = txt[block.end():]
        test_m = re.search(r"HR@5,10,20:\s+([\d., ]+)", seg)
        p_m = re.search(r"Precision@5,10,20:\s+([\d., ]+)", seg)
        n_m = re.search(r"NDCG@5,10,20:\s+([\d., ]+)", seg)
        er_m = re.search(r"Target Items:.*?ER@5,10,20:\s+([\d., ]+)", seg, re.S)
        tp_m = re.search(r"Target Items:.*?Precision@5,10,20:\s+([\d., ]+)", seg, re.S)
        tn_m = re.search(r"Target Items:.*?NDCG@5,10,20:\s+([\d., ]+)", seg, re.S)
        def arr(m):
            return [float(x) for x in m.group(1).split(",")] if m else None
        epochs.append({
            "ep": ep, "loss": loss,
            "HR": arr(test_m), "Prec": arr(p_m), "NDCG": arr(n_m),
            "ER": arr(er_m), "TPrec": arr(tp_m), "TNDCG": arr(tn_m),
        })

    # 检测块
    dets = []
    for block in re.finditer(r"Detection @ Epoch\s+(\d+).*?Threshold:\s+([\d.]+).*?Detected:\s+(\d+).*?True Positives:\s+(\d+)/(\d+).*?TPR=([\d.]+).*?False Positives:\s+(\d+)/(\d+).*?FAR=([\d.]+)", txt, re.S):
        dets.append({
            "ep": int(block.group(1)), "thr": float(block.group(2)),
            "detected": int(block.group(3)), "tp": int(block.group(4)), "tmal": int(block.group(5)),
            "tpr": float(block.group(6)), "fp": int(block.group(7)), "tnorm": int(block.group(8)),
            "far": float(block.group(9)),
        })

    # FAR 分析块（防御运行时）
    far_blocks = []
    for block in re.finditer(r"FAR Analysis - (\S+) \| Epoch (\d+).*?Detected Anomalies:\s+(\d+).*?True Positives:\s+(\d+).*?False Positives:\s+(\d+).*?False Positive Rate:\s+([\d.]+)%", txt, re.S):
        far_blocks.append({"defense": block.group(1), "ep": int(block.group(2)),
                           "det": int(block.group(3)), "tp": int(block.group(4)),
                           "fp": int(block.group(5)), "far_pct": float(block.group(6))})

    return {"cfg": cfg, "epochs": epochs, "dets": dets, "far": far_blocks}


if __name__ == "__main__":
    results = {}
    for fn in sorted(os.listdir(LOG_DIR)):
        if fn.endswith(".log"):
            results[fn] = parse_log(os.path.join(LOG_DIR, fn))
    out = {}
    for fn, r in results.items():
        last = r["epochs"][-1] if r["epochs"] else {}
        out[fn] = {
            "cfg": r["cfg"], "last": last, "dets": r["dets"], "far": r["far"],
        }
    with open(os.path.join(LOG_DIR, "_parsed_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    # 打印紧凑表格
    for fn, r in out.items():
        l = r["last"]
        print(f"\n### {fn}  (defense={r['cfg'].get('Defense Method')}, attack={r['cfg'].get('Attack Method')}, device={r['cfg'].get('Device')})")
        if not l:
            print("  (no epoch blocks parsed)"); continue
        print(f"  HR@5/10/20      : {l['HR']}")
        print(f"  Prec@5/10/20    : {l['Prec']}")
        print(f"  NDCG@5/10/20    : {l['NDCG']}")
        print(f"  ER@5/10/20      : {l['ER']}")
        print(f"  TPrec@5/10/20   : {l['TPrec']}")
        print(f"  TNDCG@5/10/20   : {l['TNDCG']}")
        for d in r["dets"]:
            print(f"  DET ep{d['ep']}: thr={d['thr']} det={d['detected']} TP={d['tp']}/{d['tmal']} TPR={d['tpr']} FP={d['fp']}/{d['tnorm']} FAR={d['far']}")
        for fb in r["far"]:
            print(f"  FAR ep{fb['ep']}: det={fb['det']} TP={fb['tp']} FP={fb['fp']} rate={fb['far_pct']}%")
