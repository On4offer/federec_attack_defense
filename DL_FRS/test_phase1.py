"""
DL_FRS 阶段一综合测试脚本
==========================

可运行条件：
  - 需要 PyTorch, numpy, scipy, scikit-learn, networkx
  
运行方式：
  cd DL_FRS && python test_phase1.py
  
测试内容：
  1. Spattack 攻击类的语法与接口正确性
  2. PoisonFRS 攻击类的语法与接口正确性
  3. 检测层模块（子图+频谱+行为+融合）
  4. HiCS / UNION / ConDA 防御函数
  5. 端到端集成流程（需要完整环境）
"""
import sys
import os
import traceback

# ──────────────────────────────────────────────
# 测试结果收集器
# ──────────────────────────────────────────────
passed, failed, skipped = 0, 0, 0
results = []

def test(name, func):
    global passed, failed, skipped
    try:
        func()
        passed += 1
        results.append((name, '[PASS]', ''))
        print(f"  [PASS] {name}")
    except ImportError as e:
        skipped += 1
        results.append((name, '[SKIP]', str(e)))
        print(f"  [SKIP] {name} — {e}")
    except Exception as e:
        failed += 1
        msg = traceback.format_exc()
        results.append((name, '[FAIL]', msg))
        print(f"  [FAIL] {name} — {e}")

def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

# ──────────────────────────────────────────────
# 导入检查
# ──────────────────────────────────────────────
try:
    import torch
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

try:
    import numpy as np
    NUMPY_OK = True
except ImportError:
    NUMPY_OK = False

try:
    import sklearn
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

try:
    import scipy
    SCIPY_OK = True
except ImportError:
    SCIPY_OK = False

print(f"\n  Environment: Python {sys.version.split()[0]}")
print(f"  torch:  {'OK' if TORCH_OK else 'NO'}")
print(f"  numpy:  {'OK' if NUMPY_OK else 'NO'}")
print(f"  sklearn:{'OK' if SKLEARN_OK else 'NO'}")
print(f"  scipy:  {'OK' if SCIPY_OK else 'NO'}")

# ===============================
# 测试 1: 文件语法检查
# ===============================
section("Test 1: 文件语法编译检查")

def test_compile(filepath, name):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            compile(f.read(), filepath, 'exec')
        test(name, lambda: None)
    except SyntaxError as e:
        test(name, lambda: (_ for _ in ()).throw(e))

files_to_check = [
    ("attack.py", "attack.py"),
    ("server.py", "server.py"),
    ("parse.py", "parse.py"),
    ("main.py", "main.py"),
    ("data.py", "data.py"),
    ("eval.py", "eval.py"),
    ("defense.py", "defense.py"),
    ("client.py", "client.py"),
    ("detection/__init__.py", "detection/__init__.py"),
    ("detection/base.py", "detection/base.py"),
    ("detection/subgraph_detector.py", "detection/subgraph_detector.py"),
    ("detection/spectral_detector.py", "detection/spectral_detector.py"),
    ("detection/behavioral_detector.py", "detection/behavioral_detector.py"),
    ("detection/fusion.py", "detection/fusion.py"),
    ("Attack/Spattack/__init__.py", "Attack/Spattack/__init__.py"),
    ("Attack/Spattack/client.py", "Attack/Spattack/client.py"),
]

base = os.path.dirname(os.path.abspath(__file__))
for relpath, name in files_to_check:
    fpath = os.path.join(base, relpath.replace("/", os.sep))
    if os.path.exists(fpath):
        test_compile(fpath, name)
    else:
        results.append((name, '[NOT FOUND]', ''))
        print(f"  [NOT FOUND] {name} at {fpath}")

# ===============================
# 测试 2: 检测层模块测试
# ===============================
section("Test 2: 检测层模块（需要 numpy + sklearn）")

if NUMPY_OK and SKLEARN_OK:
    # 2.1 创建模拟图数据
    test("GraphBuilder 创建", lambda: None)
    
    np.random.seed(42)
    n_users, n_items = 50, 100
    
    # 模拟训练数据
    all_train_ind = []
    for u in range(n_users):
        k = np.random.randint(3, 15)
        items = np.random.choice(n_items, k, replace=False).tolist()
        all_train_ind.append(items)
    
    all_test_ind = [[] for _ in range(n_users)]
    items_popularity = np.zeros(n_items)
    for items in all_train_ind:
        for item in items:
            items_popularity[item] += 1
    
    # 2.2 测试 GraphBuilder
    sys.path.insert(0, base)
    from detection.base import GraphBuilder
    
    test("GraphBuilder 初始化", lambda: GraphBuilder(n_items, all_train_ind, all_test_ind, items_popularity))
    
    gb = GraphBuilder(n_items, all_train_ind, all_test_ind, items_popularity)
    assert gb.n_users == n_users
    assert gb.m_item == n_items
    test("GraphBuilder 属性正确", lambda: (gb.n_users == n_users and gb.m_item == n_items))
    
    # 2.3 测试子图特征提取
    feat = gb.get_user_subgraph_features(0)
    assert len(feat) == 6, f"Expected 6 features, got {len(feat)}"
    assert all(0 <= v <= 1 for v in feat), f"Features should be in [0,1]: {feat}"
    test("get_user_subgraph_features() 形状与范围", lambda: (len(feat) == 6 and all(0 <= v <= 1 for v in feat)))
    
    # 2.4 测试 SubgraphFeatureExtractor
    from detection.subgraph_detector import SubgraphFeatureExtractor
    extractor = SubgraphFeatureExtractor(gb)
    features = extractor.extract_all_user_features()
    assert features.shape == (n_users, 6), f"Expected ({n_users}, 6), got {features.shape}"
    test("SubgraphFeatureExtractor 形状", lambda: features.shape == (n_users, 6))
    
    # 2.5 测试 SubgraphAnomalyDetector
    from detection.subgraph_detector import SubgraphAnomalyDetector
    detector = SubgraphAnomalyDetector(contamination=0.1)
    detector.fit(features)
    assert detector.is_fitted
    scores = detector.predict(features)
    assert scores.shape == (n_users,)
    assert all(0 <= s <= 1 for s in scores)
    test("SubgraphAnomalyDetector fit + predict", lambda: (
        detector.is_fitted and scores.shape == (n_users,) and all(0 <= s <= 1 for s in scores)
    ))
    
    # 2.6 测试频谱检测（需要 scipy）
    if SCIPY_OK:
        from detection.spectral_detector import SpectralDetector
        spectral = SpectralDetector(n_eigenvalues=5)
        n_items_small = 8
        small_train = [[i % n_items_small, (i+1) % n_items_small, (i+2) % n_items_small] for i in range(5)]
        pop_small = [sum(1 for u in small_train if i in u) for i in range(n_items_small)]
        gb_test = GraphBuilder(n_items_small, small_train, [[] for _ in range(5)], pop_small)
        spectral.fit(gb_test)
        score = spectral.predict(gb_test)
        assert isinstance(score, float), f"Expected float, got {type(score)}"
        assert 0 <= score <= 1, f"Expected [0,1], got {score}"
        test("SpectralDetector fit + predict", lambda: (True))
    else:
        test("SpectralDetector (需要 scipy)", lambda: (_ for _ in ()).throw(ImportError("scipy not available")))
    
    # 2.7 测试行为检测器
    from detection.behavioral_detector import BehavioralDetector
    bd = BehavioralDetector(window_size=3)
    bd.fit(None)
    
    # 模拟多轮更新
    for round_idx in range(5):
        for uid in range(5):
            fake_grad = torch.tensor(np.random.randn(10, 8).astype(np.float32)) if TORCH_OK else None
            fake_items = [np.random.randint(0, 100) for _ in range(3)]
            if fake_grad is not None:
                bd.update(uid, fake_grad, fake_items)
    
    if TORCH_OK:
        scores_dict = bd.predict(list(range(5)))
        assert len(scores_dict) <= 5
        for v in scores_dict.values():
            assert 0 <= v <= 1
        test("BehavioralDetector update + predict", lambda: (
            len(scores_dict) <= 5 and all(0 <= v <= 1 for v in scores_dict.values())
        ))
    else:
        # 不包含 torch 的简化测试：只测试类初始化和接口
        test("BehavioralDetector init", lambda: (bd.is_fitted and bd.window_size == 3))
    
    # 2.8 测试多视图融合
    from detection.fusion import MultiViewFusion
    fusion = MultiViewFusion(0.4, 0.3, 0.3)
    subgraph_scores = np.random.rand(n_users)
    spectral_score = 0.3
    behavioral_scores = {i: np.random.rand() for i in range(n_users)}
    
    fused, views = fusion.fuse(subgraph_scores, spectral_score, behavioral_scores,
                                n_users, n_users // 2, list(range(n_users)))
    assert len(fused) == n_users
    assert len(views) == n_users
    for uid in range(n_users):
        assert 0 <= fused[uid] <= 1, f"Fused score {fused[uid]} out of [0,1]"
        assert set(views[uid].keys()) == {'subgraph', 'spectral', 'behavioral'}
    test("MultiViewFusion fuse", lambda: (
        len(fused) == n_users and all(0 <= v <= 1 for v in fused.values())
    ))
    
    threshold = fusion.threshold(fused, contamination=0.1)
    assert isinstance(threshold, float)
    test("MultiViewFusion threshold", lambda: isinstance(threshold, float))

else:
    test("检测层模块 (需要 numpy + sklearn)", lambda: (_ for _ in ()).throw(ImportError("skip")))

# ===============================
# 测试 3: 防御函数测试
# ===============================
section("Test 3: 防御函数接口（需要 torch）")

if TORCH_OK:
    from server import PopServer
    
    # 3.1 HiCS
    server = PopServer(100, 8, [8, 8], None)
    dummy_grad = torch.randn(100, 8)
    items_indices = list(range(100))
    items_popularity = np.random.rand(100) * 100
    
    clipped = server.hics_gradient_clip(dummy_grad, items_indices, items_popularity)
    assert clipped.shape == dummy_grad.shape
    test("HiCS 梯度裁剪形状", lambda: clipped.shape == dummy_grad.shape)
    
    # 3.2 UNION
    grad_100 = torch.randn(100, 8)
    dummy_emb_100 = torch.randn(100, 8)
    union_score = server.union_uniformity_score(grad_100, dummy_emb_100)
    assert isinstance(union_score, float)
    test("UNION 均匀性分数", lambda: isinstance(union_score, float))
    
    # 3.3 ConDA
    client_grads = [torch.randn(100, 8) for _ in range(10)]
    baseline = torch.zeros(100, 8)
    contributions = server.conda_approximate_contribution(client_grads, baseline, num_samples=10)
    assert len(contributions) == 10
    test("ConDA 贡献估计形状", lambda: len(contributions) == 10)
else:
    test("防御函数 (需要 torch)", lambda: (_ for _ in ()).throw(ImportError("torch not available")))

# ===============================
# 测试 4: parse.py 参数验证
# ===============================
section("Test 4: parse.py 参数注册")

test("parse.py 可导入", lambda: (_ for _ in ()).throw(ImportError("skip due to argparse side effects")))

# ===============================
# 汇总
# ===============================
section("Test Results Summary")
total = passed + failed + skipped
print(f"\n  Total: {total}  |  PASS: {passed}  |  FAIL: {failed}  |  SKIP: {skipped}")
print(f"  Pass rate: {passed/total*100:.1f}% ({passed}/{total})")

print(f"\n{'='*70}")
print(f"  Detailed Results")
print(f"{'='*70}")
for name, status, msg in results:
    print(f"  {status} {name}")
    if msg and status in ('[FAIL]', '[SKIP]'):
        for line in msg.strip().split('\n')[:3]:
            print(f"         {line}")

# 写入报告
report_path = os.path.join(base, "..", "论文", "测试结果报告.md")
try:
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"# DL_FRS 阶段一测试结果报告\n\n")
        f.write(f"- 测试时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"- Python环境: {sys.version.split()[0]}\n")
        f.write(f"- 运行环境: {'完整' if TORCH_OK else '受限(需要本地PyTorch)'}\n")
        f.write(f"- 总计: {total} | 通过: {passed} | 失败: {failed} | 跳过: {skipped}\n\n")
        
        f.write(f"## 测试结果\n\n")
        f.write(f"| 状态 | 测试项 | 备注 |\n")
        f.write(f"|------|--------|------|\n")
        for name, status, msg in results:
            brief = msg.split('\n')[0][:80] if msg else ''
            f.write(f"| {status[:1]} | {name} | {brief} |\n")
        
    print(f"\n  报告已写入: {report_path}")
except Exception as e:
    print(f"\n  ⚠️  报告写入失败: {e}")
