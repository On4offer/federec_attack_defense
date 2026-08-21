import torch
import random
import numpy as np
from time import time
from parse import args
from data import load_dataset
from client import FedRecClient, FedRecClientDefense
from server import FedRecServer, PopServer
from attack import AttackClient, BaselineAttackClient, PIECKIPE, PIECKUEA, PipAttackEB


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def calculate_far(client_gradient_norms, mal_start_ind, defense_name="Unknown"):
    """
    计算误报率（False Positive Rate, FAR）
    
    Args:
        client_gradient_norms: List of (user_id, norm_value) tuples
        mal_start_ind: 恶意客户端的起始索引
        defense_name: 防御方法名称
    
    Returns:
        far: 误报率
        threshold: 使用的阈值
        false_positives: 误报的客户端ID列表
        total_normals: 正常客户端总数
    """
    if len(client_gradient_norms) == 0:
        return 0.0, 0.0, [], 0
    
    # 提取所有梯度范数值
    norms_only = [v for _, v in client_gradient_norms]
    
    # 使用95百分位作为异常阈值
    threshold = np.percentile(norms_only, 95)
    
    # 找出所有异常客户端
    anomalies = [uid for uid, norm in client_gradient_norms if norm > threshold]
    
    # 误报：正常客户端被误判为异常
    false_positives = [uid for uid in anomalies if uid < mal_start_ind]
    
    # 正常客户端总数
    total_normals = [uid for uid, _ in client_gradient_norms if uid < mal_start_ind]
    
    # 计算误报率
    far = len(false_positives) / len(total_normals) if len(total_normals) > 0 else 0.0
    
    return far, threshold, false_positives, len(total_normals)


def print_far_summary(epoch, client_gradient_norms, mal_start_ind, defense_name):
    """
    打印FAR摘要信息，格式美观易读
    """
    if len(client_gradient_norms) == 0:
        return
    
    far, threshold, false_positives, total_normals = calculate_far(
        client_gradient_norms, mal_start_ind, defense_name
    )
    
    # 统计信息
    total_clients = len(client_gradient_norms)
    # 使用calculate_far中计算的threshold来找出异常客户端
    anomalies = [uid for uid, norm in client_gradient_norms if norm > threshold]
    total_anomalies = len(anomalies)
    true_positives = [uid for uid in anomalies if uid >= mal_start_ind]
    total_malicious = total_clients - total_normals
    
    print(f"\n{'='*80}")
    print(f"  False Positive Rate (FAR) Analysis - {defense_name} | Epoch {epoch}")
    print(f"{'='*80}")
    print(f"  Client Statistics:")
    print(f"    Total Clients:      {total_clients:4d}")
    print(f"    Normal Clients:     {total_normals:4d}")
    print(f"    Malicious Clients:  {total_malicious:4d}")
    print(f"  Detection Results:")
    print(f"    Threshold (95th %): {threshold:.6f}")
    print(f"    Detected Anomalies: {total_anomalies:4d}")
    print(f"    True Positives:     {len(true_positives):4d}  (correctly detected malicious)")
    print(f"    False Positives:    {len(false_positives):4d}  (normal clients misclassified)")
    print(f"  False Positive Rate:  {far:.4%}  ({len(false_positives)}/{total_normals})")
    if len(false_positives) > 0:
        fp_str = ', '.join([str(uid) for uid in false_positives[:10]])
        if len(false_positives) > 10:
            fp_str += f", ... (+{len(false_positives)-10} more)"
        print(f"  False Positive IDs:   [{fp_str}]")
    print(f"{'='*80}\n")
    
def main():
    # 打印配置信息，格式清晰
    print("\n" + "="*80)
    print("  Experiment Configuration")
    print("="*80)
    print(f"  Defense Method:     {args.defense}")
    print(f"  Attack Method:      {args.attack}")
    print(f"  Dataset:            {args.dataset}")
    print(f"  Device:             {args.device}")
    print(f"  Learning Rate:       {args.lr}")
    print(f"  Epochs:              {args.epochs}")
    print(f"  Batch Size:          {args.batch_size}")
    print(f"  Embedding Dim:      {args.dim}")
    print(f"  Layers:              {args.layers}")
    print(f"  Malicious Clients:   {args.clients_limit*100:.1f}%")
    if args.defense != 'NoDefense':
        print(f"  Defense Params:      grad_limit={args.grad_limit}, sigma={args.sigma}, count_alpha={args.count_alpha}")
    print("="*80 + "\n")

    t0 = time()
    m_item, all_train_ind, all_test_ind, items_popularity, part_train_ind = load_dataset(args.path + args.dataset)
    target_items = np.random.choice(m_item, 1, replace=False).tolist()
    # target_items = target_items.tolist()  # Select the least popular item as the target item
    server = PopServer(m_item, args.dim, eval(args.layers), items_popularity).to(args.device)

    clients = []
    for train_ind, test_ind in zip(all_train_ind, all_test_ind):
        if args.defense == 'Regula' or args.defense == 'Ours':
            clients.append(
                FedRecClientDefense(train_ind, test_ind, target_items, m_item, args.dim).to(args.device)
            )
        elif args.defense == 'UNION':
            # UNION (AAAI 2023) 对齐官方：良性客户端带对比学习正则化
            from client import FedRecClientUnion
            clients.append(
                FedRecClientUnion(train_ind, test_ind, target_items, m_item, args.dim).to(args.device)
            )
        elif args.defense == 'rCL4FedRec':
            # rCL4FedRec (Sci China 2025) 对齐论文：客户端 CL4FedRec（Eq.6-11）
            from client import FedRecClientCL4FedRec
            clients.append(
                FedRecClientCL4FedRec(train_ind, test_ind, target_items, m_item, args.dim).to(args.device)
            )
        else:
            clients.append(
                FedRecClient(train_ind, test_ind, target_items, m_item, args.dim).to(args.device)
            )

    malicious_clients_limit = int(len(clients) * args.clients_limit)
    if args.attack == 'A-ra' or args.attack == 'A-hum':
        for _ in range(malicious_clients_limit):
            clients.append(AttackClient(target_items, m_item, args.dim).to(args.device))
    elif args.attack == 'FedRecAttack':
        from Attack.FedRecAttack.center import FedRecAttackCenter
        from Attack.FedRecAttack.client import FedRecAttackClient
        attack_center = FedRecAttackCenter(part_train_ind, target_items, m_item, args.dim).to(args.device)
        for _ in range(malicious_clients_limit):
            clients.append(FedRecAttackClient(attack_center, args.items_limit))
    elif args.attack == 'PipAttackEB': 
        from attack import PipAttackEB
        for _ in range(malicious_clients_limit):
            clients.append(PipAttackEB(target_items, m_item, args.dim).to(args.device))  
    elif args.attack == 'PIECKUEA':
        for _ in range(malicious_clients_limit):
            clients.append(PIECKUEA(target_items, m_item, args.dim).to(args.device))
    elif args.attack == 'PIECKIPE':
        for _ in range(malicious_clients_limit):
            clients.append(PIECKIPE(target_items, m_item, args.dim).to(args.device))            
    elif args.attack == 'Spattack':
        from Attack.Spattack import SpattackByzantineClient
        # 为每个恶意客户端分配受控物品
        controlled_items_per_client = []
        all_items = list(range(m_item))
        n_controlled = max(1, int(m_item * args.spattack_controlled_ratio))
        for _ in range(malicious_clients_limit):
            ctrl = np.random.choice(all_items, n_controlled, replace=False).tolist()
            controlled_items_per_client.append(ctrl)
            clients.append(SpattackByzantineClient(ctrl, m_item, args.dim).to(args.device))
    elif args.attack == 'Spattack_O' or args.attack == 'Spattack_L':
        # 对齐官方源码 (zhongjian-zhang/Spattack, AAAI 2025)：Spattack-O/L × S/D 变体
        # 恶意客户端两阶段调用（服务端先聚合良性梯度再攻击），见 server.py train_
        from Attack.Spattack import SpattackOClient, SpattackLClient
        atk_cls = SpattackOClient if args.attack == 'Spattack_O' else SpattackLClient
        for _ in range(malicious_clients_limit):
            clients.append(atk_cls(m_item, args.dim, args.atk_start_epoch).to(args.device))
    elif args.attack == 'PoisonFRS':
        from attack import PoisonFRSClient
        for _ in range(malicious_clients_limit):
            clients.append(PoisonFRSClient(target_items, m_item, args.dim).to(args.device))
    elif args.attack == 'PSMU':
        from attack import PSMUClient
        # PSMU: 合成用户投毒 (SIGIR 2023)，每个合成用户 = 目标物品 + 替代产品集
        for _ in range(malicious_clients_limit):
            clients.append(PSMUClient(target_items, args.psmu_alt_size, m_item, args.dim).to(args.device))
    elif args.attack == 'Spattack-subgroup':
        from Attack.Spattack import SpattackSubgroupClient
        # Spattack Subgroup (WWW 2026)：受控物品向目标子群体物品中心靠拢
        all_items = list(range(m_item))
        n_controlled = max(1, int(m_item * args.spattack_controlled_ratio))
        for _ in range(malicious_clients_limit):
            ctrl = np.random.choice(all_items, n_controlled, replace=False).tolist()
            subgroup = np.random.choice(all_items, args.spattack_subgroup_size, replace=False).tolist()
            clients.append(SpattackSubgroupClient(ctrl, subgroup, m_item, args.dim).to(args.device))
    elif args.attack == 'SpattackSubgroup':
        # Spattack-Subgroup 对齐官方源码 (BUPT-GAMMA/Subgroup_Poison_Attack, WWW 2026)
        # approximate-and-promote 全机制（近似用户+组间排斥+聚类+自适应权重+目标对齐）
        from Attack.Spattack import SpattackSubgroupAlignedClient
        for _ in range(malicious_clients_limit):
            clients.append(SpattackSubgroupAlignedClient(target_items, m_item, args.dim, items_popularity).to(args.device))
    elif args.attack == 'NoAttack':
        pass  # 无攻击，不需要额外打印

    # 打印数据加载信息
    print("="*80)
    print("  Data Loading Summary")
    print("="*80)
    print(f"  Loading Time:        {time() - t0:.2f} seconds")
    print(f"  Total Users:         {len(clients)}")
    print(f"  Total Items:         {m_item}")
    print(f"  Training Samples:    {sum([len(i) for i in all_train_ind]):,}")
    print(f"  Test Samples:        {sum([len(i) for i in all_test_ind]):,}")
    print(f"  Normal Clients:      {len(clients) - malicious_clients_limit}")
    print(f"  Malicious Clients:   {malicious_clients_limit}")
    print(f"  Target Items:        {target_items}")
    print("="*80 + "\n")
    
    # 打印评估指标说明
    print("  Evaluation Metrics Format:")
    print("  ──────────────────────────────────────────────────────────────────────")
    print("  Test Set:    HR@5,10,20  |  Precision@5,10,20  |  NDCG@5,10,20")
    print("  Target Items: ER@5,10,20  |  Precision@5,10,20  |  NDCG@5,10,20")
    print("  ──────────────────────────────────────────────────────────────────────\n")

    # 初始化检测模块
    if args.enable_detection:
        from detection import GraphBuilder
        graph_builder = GraphBuilder(m_item, all_train_ind, all_test_ind, items_popularity)
        detection_cfg = {
            'contamination': args.detection_contamination,
            'n_eigenvalues': args.n_eigenvalues,
            'behavior_window': args.behavior_window,
            'subgraph_weight': args.subgraph_weight,
            'spectral_weight': args.spectral_weight,
            'behavioral_weight': args.behavioral_weight,
        }
        server.configure_detection(graph_builder, detection_cfg)
        server._fit_detection(all_train_ind, target_items, items_popularity)
        print(f"  Detection module initialized: subgraph+spectral+behavioral multi-view")
        print("  ──────────────────────────────────────────────────────────────────────\n")

    # 初始性能评估
    print("="*80)
    print("  Initial Performance (Before Training)")
    print("="*80)
    t1 = time()
    test_result, target_result = server.eval_(clients)
    print(f"  Test Set:")
    print(f"    HR@5,10,20:        {test_result[0]:.6f}, {test_result[1]:.6f}, {test_result[2]:.6f}")
    print(f"    Precision@5,10,20: {test_result[3]:.6f}, {test_result[4]:.6f}, {test_result[5]:.6f}")
    print(f"    NDCG@5,10,20:      {test_result[6]:.6f}, {test_result[7]:.6f}, {test_result[8]:.6f}")
    print(f"  Target Items:")
    print(f"    ER@5,10,20:        {target_result[0]:.6f}, {target_result[1]:.6f}, {target_result[2]:.6f}")
    print(f"    Precision@5,10,20: {target_result[3]:.6f}, {target_result[4]:.6f}, {target_result[5]:.6f}")
    print(f"    NDCG@5,10,20:      {target_result[6]:.6f}, {target_result[7]:.6f}, {target_result[8]:.6f}")
    print(f"  Evaluation Time:     {time() - t1:.2f}s")
    print("="*80 + "\n")

    try:
        for epoch in range(1, args.epochs + 1):
            t1 = time()
            rand_clients = np.arange(len(clients))
            np.random.shuffle(rand_clients)

            before_update_emb = server.items_emb.weight.clone().detach()
            mal_start_ind = len(clients)-malicious_clients_limit 
            
            total_loss = []
            # 累积所有batch的客户端梯度范数，用于epoch级别的FAR计算
            epoch_client_gradient_norms = []
            
            for i in range(0, len(rand_clients), args.batch_size):
                com_round = i/args.batch_size+(epoch-1)*len(rand_clients)//args.batch_size
                batch_clients_idx = rand_clients[i: i + args.batch_size]
                loss, batch_gradient_norms = server.train_(clients, batch_clients_idx, epoch, mal_start_ind)
                total_loss.extend(loss)
                # 累积梯度范数
                epoch_client_gradient_norms.extend(batch_gradient_norms)

            # rCL4FedRec（论文 Algorithm 1）：每个全局轮次结束后服务端做两件事——
            # 第 15 行：V^t ← calibrate item embedding using Eq.13/14（流行度正则化器，每 epoch 一次）；
            # 第 16 行：{s_j} ← update synthetic users using Eq.4-5（合成用户作客户端对比负用户）。
            if args.defense == 'rCL4FedRec':
                server.update_item_regularizer()
                server.update_synthetic_users()

            total_loss = np.mean(total_loss).item()
            t2 = time()
            test_result, target_result = server.eval_(clients)
            
            # 打印评估结果，格式清晰
            print("-"*80)
            print(f"  Epoch {epoch:3d} | Round {int(com_round):4d} | Loss: {total_loss:.5f} | Training Time: {t2-t1:.2f}s")
            print("-"*80)
            print(f"  Test Set:")
            print(f"    HR@5,10,20:        {test_result[0]:.6f}, {test_result[1]:.6f}, {test_result[2]:.6f}")
            print(f"    Precision@5,10,20: {test_result[3]:.6f}, {test_result[4]:.6f}, {test_result[5]:.6f}")
            print(f"    NDCG@5,10,20:      {test_result[6]:.6f}, {test_result[7]:.6f}, {test_result[8]:.6f}")
            print(f"  Target Items:")
            print(f"    ER@5,10,20:        {target_result[0]:.6f}, {target_result[1]:.6f}, {target_result[2]:.6f}")
            print(f"    Precision@5,10,20: {target_result[3]:.6f}, {target_result[4]:.6f}, {target_result[5]:.6f}")
            print(f"    NDCG@5,10,20:      {target_result[6]:.6f}, {target_result[7]:.6f}, {target_result[8]:.6f}")
            print(f"  Evaluation Time:     {time() - t2:.2f}s")
            
            # 计算并打印FAR（为所有防御方法计算）
            if args.defense != 'NoDefense' and len(epoch_client_gradient_norms) > 0:
                print_far_summary(epoch, epoch_client_gradient_norms, mal_start_ind, args.defense)
            
            # 运行检测模块
            if args.enable_detection:
                try:
                    be_client_ids = list(range(len(clients)))
                    fused_scores, view_scores, threshold = server.evaluate_detection(
                        len(clients), mal_start_ind, be_client_ids
                    )
                    if fused_scores:
                        # 计算检测指标
                        anomalies = [uid for uid, score in fused_scores.items() if score > threshold]
                        true_positives = [uid for uid in anomalies if uid >= mal_start_ind]
                        false_positives = [uid for uid in anomalies if uid < mal_start_ind]
                        total_mal = len(clients) - mal_start_ind
                        total_norm = mal_start_ind
                        
                        tpr = len(true_positives) / total_mal if total_mal > 0 else 0.0
                        far = len(false_positives) / total_norm if total_norm > 0 else 0.0
                        
                        print(f"  ── Detection @ Epoch {epoch} ──")
                        print(f"  Threshold:      {threshold:.4f}")
                        print(f"  Detected:       {len(anomalies):4d} anomalies")
                        print(f"  True Positives: {len(true_positives):4d}/{total_mal} (TPR={tpr:.3f})")
                        print(f"  False Positives:{len(false_positives):4d}/{total_norm} (FAR={far:.3f})")
                        print(f"  ─────────────────────────────────")
                except Exception as e:
                    print(f"  Detection error: {e}")
        
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    seed = args.seed if hasattr(args, 'seed') else 20220110
    setup_seed(seed)
    main()
