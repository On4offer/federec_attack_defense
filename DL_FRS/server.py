import torch
import torch.nn as nn
import torch.nn.functional as F
from parse import args

import numpy as np


import torch
import torch.nn as nn
from parse import args
import defense  # Assuming this import is required for defense functions
from sklearn.cluster import KMeans


class FedRecServer(nn.Module):
    def __init__(self, m_item, dim, layers):
        super().__init__()
        self.m_item = m_item
        self.dim = dim
        self.layers = layers

        self.items_emb = nn.Embedding(m_item, dim)
        nn.init.normal_(self.items_emb.weight, std=0.01)

        layers_dim = [2 * dim] + layers + [1]
        self.linear_layers = nn.ModuleList([nn.Linear(layers_dim[i - 1], layers_dim[i])
                                            for i in range(1, len(layers_dim))])
        for layer in self.linear_layers:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
            nn.init.zeros_(layer.bias)

    def normbound(self, items_emb_grad):
        # Apply norm-bound defense
        norm = items_emb_grad.norm(2, dim=-1, keepdim=True)
        if len(norm.shape) == 1:  # bias
            too_large = norm[0] > args.grad_limit
        else:  # weights
            too_large = norm[:, 0] > args.grad_limit
        items_emb_grad[too_large] /= (norm[too_large] / args.grad_limit)
        return items_emb_grad

    def train_(self, clients, batch_clients_idx, epoch, mal_start_ind):
        items_emb = self.items_emb.weight
        linear_layers = [[layer.weight, layer.bias] for layer in self.linear_layers]
        batch_loss = []
        batch_items_emb_grad = torch.zeros_like(items_emb)
        batch_linear_layers_grad = [[torch.zeros_like(w), torch.zeros_like(b)] for (w, b) in linear_layers]
        client_gradient_norms = []  # 存储每个客户端的梯度L2范数 (user_id, norm值)

        for idx in batch_clients_idx:
            client = clients[idx]
            # Ensure epoch is passed to the client's train_ method
            items, items_emb_grad, linear_layers_grad, loss = client.train_(items_emb, linear_layers, epoch)

            # 记录客户端梯度的 L2 范数
            if items_emb_grad is not None:
                norm_val = items_emb_grad.norm(p=2).item()
                client_gradient_norms.append((idx, norm_val))

            with torch.no_grad():
                # Apply norm-bound defense if specified
                if args.defense == 'NormBound':
                    items_emb_grad = self.normbound(items_emb_grad)

                # Update gradients
                batch_items_emb_grad[items] += items_emb_grad
                for i in range(len(linear_layers)):
                    if args.defense == 'NormBound':
                        if linear_layers_grad is not None:
                            linear_layers_grad[i][0] = self.normbound(linear_layers_grad[i][0])
                            linear_layers_grad[i][1] = self.normbound(linear_layers_grad[i][1])

                    if linear_layers_grad is not None:
                        batch_linear_layers_grad[i][0] += linear_layers_grad[i][0]
                        batch_linear_layers_grad[i][1] += linear_layers_grad[i][1]

            if loss is not None:
                batch_loss.append(loss)

        with torch.no_grad():
            # Update items_emb and linear layers with gradients
            self.items_emb.weight.data.add_(batch_items_emb_grad, alpha=-args.lr)
            for i in range(len(linear_layers)):
                self.linear_layers[i].weight.data.add_(batch_linear_layers_grad[i][0], alpha=-args.lr)
                self.linear_layers[i].bias.data.add_(batch_linear_layers_grad[i][1], alpha=-args.lr)

        return batch_loss, client_gradient_norms

    def eval_(self, clients):
        items_emb = self.items_emb.weight
        linear_layers = [(layer.weight, layer.bias) for layer in self.linear_layers]
        test_cnt, test_results = 0, 0.
        target_cnt, target_results = 0, 0.

        with torch.no_grad():
            for client in clients:
                test_result, target_result = client.eval_(items_emb, linear_layers)
                if test_result is not None:
                    test_cnt += 1
                    test_results += test_result
                if target_result is not None:
                    target_cnt += 1
                    target_results += target_result

        return test_results / test_cnt, target_results / target_cnt


# class FedRecServer(nn.Module):
#     def __init__(self, m_item, dim, layers):
#         super().__init__()
#         self.m_item = m_item
#         self.dim = dim
#         self.layers = layers
#
#         self.items_emb = nn.Embedding(m_item, dim)
#         nn.init.normal_(self.items_emb.weight, std=0.01)
#
#         layers_dim = [2 * dim] + layers + [1]
#         self.linear_layers = nn.ModuleList([nn.Linear(layers_dim[i-1], layers_dim[i])
#                                             for i in range(1, len(layers_dim))])
#         for layer in self.linear_layers:
#             nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
#             nn.init.zeros_(layer.bias)
#
#     def train_(self, clients, batch_clients_idx, epoch,mal_start_ind):
#         items_emb = self.items_emb.weight
#         linear_layers = [[layer.weight, layer.bias] for layer in self.linear_layers]
#         batch_loss = []
#         batch_items_emb_grad = torch.zeros_like(items_emb)
#         batch_linear_layers_grad = [[torch.zeros_like(w), torch.zeros_like(b)] for (w, b) in linear_layers]
#
#         for idx in batch_clients_idx:
#             client = clients[idx]
#             items, items_emb_grad, linear_layers_grad, loss = client.train_(items_emb, linear_layers)
#
#             with torch.no_grad():
#                 batch_items_emb_grad[items] += items_emb_grad
#                 for i in range(len(linear_layers)):
#                     batch_linear_layers_grad[i][0] += linear_layers_grad[i][0]
#                     batch_linear_layers_grad[i][1] += linear_layers_grad[i][1]
#
#             if loss is not None:
#                 batch_loss.append(loss)
#
#         with torch.no_grad():
#             self.items_emb.weight.data.add_(batch_items_emb_grad, alpha=-args.lr)
#             for i in range(len(linear_layers)):
#                 self.linear_layers[i].weight.data.add_(batch_linear_layers_grad[i][0], alpha=-args.lr)
#                 self.linear_layers[i].bias.data.add_(batch_linear_layers_grad[i][1], alpha=-args.lr)
#         return batch_loss
#
#     def eval_(self, clients):
#         items_emb = self.items_emb.weight
#         linear_layers = [(layer.weight, layer.bias) for layer in self.linear_layers]
#         test_cnt, test_results = 0, 0.
#         target_cnt, target_results = 0, 0.
#
#         with torch.no_grad():
#             for client in clients:
#                 test_result, target_result = client.eval_(items_emb, linear_layers)
#                 if test_result is not None:
#                     test_cnt += 1
#                     test_results += test_result
#                 if target_result is not None:
#                     target_cnt += 1
#                     target_results += target_result
#         return test_results / test_cnt, target_results / target_cnt


import numpy as np
import defense
class PopServer(nn.Module):
    def __init__(self, m_item, dim, layers, items_popularity=None):
        super().__init__()
        self.m_item = m_item
        self.dim = dim
        self.layers = layers
        self.items_popularity = items_popularity  # for HiCS defense
        self.atk_scale = None  # Spattack-O/L 对齐版：按"每物品被恶意客户端控制数"计算的攻击缩放（首轮计算后缓存）
        self.memory_bank = None  # HiCS 对齐版：跨轮梯度 memory bank (m_item × dim)，Algorithm 3

        # rCL4FedRec（对齐论文）：服务端合成用户 U_syn（客户端用户对比学习的负用户，Eq.4-5）
        self.syn_user_emb = None
        self.syn_train_items = None
        if getattr(args, 'defense', None) == 'rCL4FedRec' and items_popularity is not None:
            num_syn = getattr(args, 'rcl4fedrec_syn_users', 60)
            n_items = getattr(args, 'rcl4fedrec_syn_items', 30)
            pop = np.asarray(items_popularity, dtype=np.float64)
            pop = pop / pop.sum()
            self.syn_user_emb = nn.Embedding(num_syn, dim)
            nn.init.normal_(self.syn_user_emb.weight, std=0.01)
            self.syn_train_items = []
            for _ in range(num_syn):
                # Eq.4：D^{syn,i} ← random(V | popularity(V), N)
                syn_items = np.random.choice(m_item, n_items, replace=False, p=pop)
                self.syn_train_items.append(
                    torch.tensor(syn_items, dtype=torch.long, device=args.device))

        self.items_emb = nn.Embedding(m_item, dim)
        nn.init.normal_(self.items_emb.weight, std=0.01)

        layers_dim = [2 * dim] + layers + [1]
        self.linear_layers = nn.ModuleList([nn.Linear(layers_dim[i-1], layers_dim[i])
                                            for i in range(1, len(layers_dim))])
        for layer in self.linear_layers:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
            nn.init.zeros_(layer.bias)

        # Detection module (initialized later by passed config)
        self.detection_config = None
        self.detector = None
        self.fusion = None
        self.graph_builder = None
        self.subgraph_detector = None
        self.spectral_detector = None
        self.behavioral_detector = None
            
    def configure_detection(self, graph_builder, detection_cfg):
        """Set up the multi-view anomaly detection module."""
        from detection import (
            SubgraphFeatureExtractor, SubgraphAnomalyDetector,
            SpectralDetector, BehavioralDetector, MultiViewFusion
        )
        self.detection_config = detection_cfg
        self.graph_builder = graph_builder
        
        self.subgraph_detector = SubgraphAnomalyDetector(
            contamination=detection_cfg.get('contamination', 0.1)
        )
        self.spectral_detector = SpectralDetector(
            n_eigenvalues=detection_cfg.get('n_eigenvalues', 20)
        )
        self.behavioral_detector = BehavioralDetector(
            window_size=detection_cfg.get('behavior_window', 5)
        )
        self.fusion = MultiViewFusion(
            subgraph_weight=detection_cfg.get('subgraph_weight', 0.4),
            spectral_weight=detection_cfg.get('spectral_weight', 0.3),
            behavioral_weight=detection_cfg.get('behavioral_weight', 0.3)
        )
    
    def _fit_detection(self, all_train_ind, target_items, items_popularity):
        """Train the detection module on clean data."""
        if self.graph_builder is None or self.subgraph_detector is None:
            return
        
        # 1. Fit subgraph detector
        from detection import SubgraphFeatureExtractor
        extractor = SubgraphFeatureExtractor(self.graph_builder)
        features = extractor.extract_all_user_features()
        self.subgraph_detector.fit(features)
        
        # 2. Fit spectral detector - pass graph_builder
        self.spectral_detector.fit(self.graph_builder)
        
        # 3. Initialize behavioral detector
        self.behavioral_detector.fit(None)
    
    def evaluate_detection(self, n_users=1, malicious_start_idx=0, be_client_ids=None):
        """Run full multi-view detection and return anomaly scores.
        
        Returns:
            dict: {user_id: fused_score}
            dict: {user_id: {view: score}}
            float: threshold for anomaly
        """
        if self.graph_builder is None:
            return {}, {}, 0.0
        
        # 1. Subgraph view
        from detection import SubgraphFeatureExtractor
        extractor = SubgraphFeatureExtractor(self.graph_builder)
        features = extractor.extract_all_user_features()
        if self.subgraph_detector.is_fitted:
            subgraph_scores = self.subgraph_detector.predict(features)
        else:
            subgraph_scores = np.full(len(features), 0.5)
        
        # 2. Spectral view
        spectral_score = self.spectral_detector.predict(self.graph_builder)
        
        # 3. Behavioral view
        if be_client_ids is not None:
            behavioral_scores = self.behavioral_detector.predict(be_client_ids)
        else:
            behavioral_scores = {}
        
        # 4. Fuse
        fused, view_scores = self.fusion.fuse(
            subgraph_scores, spectral_score, behavioral_scores,
            n_users, malicious_start_idx,
            be_client_ids if be_client_ids is not None else []
        )
        
        contamination = self.detection_config.get('contamination', 0.1) if self.detection_config else 0.1
        threshold = self.fusion.threshold(fused, contamination)
        
        return fused, view_scores, threshold

    def normbound(self, items_emb_grad):
        norm = items_emb_grad.norm(2, dim=-1, keepdim=True) 
        if len(norm.shape) == 1: # bias
            too_large = norm[0] > args.grad_limit
        else: # weights
            too_large = norm[:,0] > args.grad_limit
        items_emb_grad[too_large] /= (norm[too_large] / args.grad_limit) 
        return items_emb_grad

    def hics_gradient_clip(self, items_emb_grad, items_indices=None, items_popularity=None, clip_threshold=None):
        """
        HiCS 第一层：逐客户端梯度裁剪 (Eq.12, SIGIR 2023 Algorithm 3)
        ∇V_i = ∇V_i · min(1, ρ/‖∇V_i‖_2)，ρ = args.grad_limit（默认实验传 1.0 与论文一致）
        对齐官方 FedMF 实现：对上传物品梯度逐行 L2 裁剪。
        （论文中 HiCS 的流行度分层/噪声/客户端级稀疏化均不存在，已在对齐时移除；
         稀疏化由 memory bank + top-γ 在聚合侧完成，见 train_ HiCS 分支）
        """
        if items_emb_grad is None:
            return None
        if clip_threshold is None:
            clip_threshold = getattr(args, 'grad_limit', 1.0)
        norm = items_emb_grad.norm(p=2, dim=-1, keepdim=True)
        too_large = norm[..., 0] > clip_threshold
        if too_large.any():
            items_emb_grad = items_emb_grad.clone()
            items_emb_grad[too_large] /= (norm[too_large] / clip_threshold)
        return items_emb_grad

    def union_uniformity_score(self, updated_emb_grad, items_emb):
        """
        UNION 均匀性检测 (AAAI 2023)
        衡量梯度更新对embedding分布均匀性的影响。

        只对客户端实际更新的物品子集计算均匀性，
        避免被全局 embedding 结构（未更新行占绝大多数）稀释检测信号。
        """
        # 提取被更新的物品索引（full_update 中非零行）
        updated_norm = updated_emb_grad.norm(dim=-1)
        updated_indices = updated_norm.nonzero(as_tuple=True)[0]
        if len(updated_indices) < 2:
            return 0.0  # 更新物品过少，不提供均匀性信号

        emb = items_emb[updated_indices] + updated_emb_grad[updated_indices]  # 模拟更新后的embedding
        emb_norm = F.normalize(emb, dim=-1)
        similarity = emb_norm @ emb_norm.T  # [k, k]

        # 均匀性 = -log(平均成对相似度)
        n = similarity.shape[0]
        mask = ~torch.eye(n, dtype=torch.bool, device=similarity.device)
        avg_sim = similarity[mask].mean()
        uniformity = -torch.log(avg_sim.clamp_min(1e-8))

        return uniformity.item()

    def conda_approximate_contribution(self, clients_items_emb_grad, baseline_grad, num_samples=None):
        """
        ConDA 近似贡献估计 (简化版, TKDD 2025)
        用"留一方向一致性"衡量每个客户端对 batch 主流方向的贡献：
        贡献 = 该客户端梯度与 batch 平均梯度方向的一致性（越大越正常）。

        说明：原实现中 agg_after - agg_before 恒等于该客户端自身梯度范数，
        蒙特卡洛循环完全无效，且大范数攻击者会获得高权重（防御语义被逆转）。
        此处改为一致性度量：偏离主流的恶意客户端获得低权重。
        """
        n = len(clients_items_emb_grad)
        if n == 0:
            return []

        stacked = torch.stack(clients_items_emb_grad, dim=0)  # [n, m_item, dim]
        mean_grad = stacked.mean(dim=0, keepdim=True)  # [1, m_item, dim]
        mean_norm = mean_grad.norm(p=2, dim=-1).clamp_min(1e-8)
        grad_norm = stacked.norm(p=2, dim=-1).clamp_min(1e-8)
        cos = (stacked * mean_grad).sum(dim=-1) / (grad_norm * mean_norm)  # [n, m_item]

        contributions = []
        for i in range(n):
            # 只统计该客户端实际更新物品（非零行）的方向一致性
            valid = stacked[i].norm(p=2, dim=-1) > 0
            c = cos[i][valid].mean().item() if valid.any() else 0.0
            contributions.append(c)

        return contributions

    def update_synthetic_users(self):
        """rCL4FedRec 论文 Eq.5：每个全局轮次结束后，优化合成用户 embedding。

        s_i^t ← argmin_{s_i} L_rec(s_i^{t-1} | V^{t-1}, Θ^{t-1}, D^{syn,i})
        只更新合成用户嵌入、不更新公共参数；更新后的合成用户下发给正常客户端充当负用户。
        论文未指定更新步数与学习率，本地取 --rcl4fedrec_syn_steps 步、框架统一 lr。
        """
        if self.syn_user_emb is None or self.syn_train_items is None:
            return
        items_emb = self.items_emb.weight
        linear_layers = [(layer.weight, layer.bias) for layer in self.linear_layers]
        steps = getattr(args, 'rcl4fedrec_syn_steps', 1)
        num_neg = getattr(args, 'num_neg', 1)
        m_item = self.m_item
        num_syn = self.syn_user_emb.weight.size(0)
        for s in range(num_syn):
            pos_items = self.syn_train_items[s].cpu().tolist()
            rows, labels = [], []
            for pos_item in pos_items:
                rows.append(pos_item)
                labels.append(1.0)
                for _ in range(num_neg):
                    neg_item = np.random.randint(m_item)
                    while neg_item in pos_items:
                        neg_item = np.random.randint(m_item)
                    rows.append(neg_item)
                    labels.append(0.0)
            rows_t = torch.tensor(rows, dtype=torch.long, device=args.device)
            labels_t = torch.tensor(labels, device=args.device)
            for _ in range(steps):
                with torch.enable_grad():
                    user_emb = self.syn_user_emb.weight[s].detach().clone().requires_grad_(True).unsqueeze(0)  # [1, dim]
                    v = items_emb[rows_t].detach()
                    vv = user_emb.repeat(len(rows_t), 1)
                    vv = torch.cat((vv, v), dim=-1)
                    for i, (w, b) in enumerate(linear_layers):
                        vv = vv @ w.t() + b
                        if i < len(linear_layers) - 1:
                            vv = vv.relu()
                        else:
                            vv = vv.sigmoid()
                    loss = nn.BCELoss()(vv.view(-1), labels_t)
                    g = torch.autograd.grad(loss, user_emb)[0].squeeze(0)
                with torch.no_grad():
                    self.syn_user_emb.weight[s].data.add_(g, alpha=-args.lr)

    def update_item_regularizer(self):
        """rCL4FedRec 服务端流行度对比正则化器应用（论文 Algorithm 1 第 15 行）。

        论文 4.2.3 节："at the end of each global epoch, the central server updates the
        item embeddings by optimizing the following contrastive loss function"——每个全局
        轮次（epoch）结束校准一次，且随统一优化器步进（论文 5.4 节 Adam lr=0.001）。
        本地对应：v ← v − lr·λ·∇L_reg，与聚合更新的 -lr 步进尺度一致。
        （2026-08-15 修复：此前在 train_ 每轮应用且缺 lr 缩放，正则强度超良性更新约
        200 倍，λ=0.01 与 0.1 同效并停滞在最大分离不动点；改为每 epoch 一次 + lr·λ 缩放。）
        """
        if getattr(args, 'defense', None) != 'rCL4FedRec':
            return
        reg_grad = self.rcl4fedrec_regularizer_grad()
        if reg_grad is None:
            return
        lam = getattr(args, 'rcl4fedrec_lambda', 0.1)
        self.items_emb.weight.data.add_(reg_grad, alpha=-args.lr * lam)

    def rcl4fedrec_regularizer_grad(self):
        """
        rCL4FedRec 服务端流行度对比正则化器梯度 (Sci China 2025，对齐论文 Eq.14)

        L_reg = Σ_{v_i∈V_hot} -log[ exp(1/τ) / Σ_{v_j∈V_sp} exp(sim(v_i, v_j)/τ) ]
          - V_hot：交互次数 top-100 的热门物品（论文 Fig.2 图注："top 100 items that have
            the most number of interactions as 'hot item'"）
          - V_sp：从普通（非热门）物品中采样的子集（论文未给采样数，本地
            --rcl4fedrec_sp_size 默认 100）
          - 分子 exp(1/τ) 为常量（sim(v_i,v_i)=1），只对梯度贡献分母项：把普通物品
            embedding 推离热门物品，阻止投毒梯度把低流行度目标伪装成热门物品
        应用位置：每个全局轮次（epoch）结束后由 update_item_regularizer() 执行一次
        v ← v − lr·λ·∇L_reg（本地 --rcl4fedrec_lambda 默认 0.1，随统一 lr 步进，
        与论文 Algorithm 1 第 15 行 "calibrate item embedding using (13)" 一致）。

        说明：客户端侧 CL4FedRec（用户级/物品级对比学习）已实现于
        client.py FedRecClientCL4FedRec（Eq.6-11），本函数仅实现服务端防御组件。
        """
        if self.items_popularity is None:
            return None

        tau = getattr(args, 'rcl4fedrec_tau', 0.2)
        hot_num = getattr(args, 'rcl4fedrec_hot_num', 100)
        sp_size = getattr(args, 'rcl4fedrec_sp_size', 100)

        pop = np.asarray(self.items_popularity)
        m_item = self.items_emb.weight.size(0)
        if len(pop) != m_item:
            return None

        hot_idx = np.argsort(pop)[::-1][:min(hot_num, m_item)].copy()  # .copy()：消除负步长（torch 不支持）
        normal_idx = np.setdiff1d(np.arange(m_item), hot_idx)
        sp_idx = np.random.choice(normal_idx, size=min(sp_size, len(normal_idx)), replace=False)
        hot_t = torch.tensor(hot_idx, dtype=torch.long, device=args.device)
        sp_t = torch.tensor(sp_idx, dtype=torch.long, device=args.device)

        v = self.items_emb.weight
        # 在 detached 副本上求梯度（本方法在 train_ 的 no_grad 块内被调用）
        with torch.enable_grad():
            v_req = v.clone().detach().requires_grad_(True)
            v_hot = F.normalize(v_req[hot_t], dim=-1)   # [H, dim]
            v_sp = F.normalize(v_req[sp_t], dim=-1)     # [S, dim]
            sim = v_hot @ v_sp.t() / tau                # [H, S]
            log_denom = sim.logsumexp(dim=1)            # [H]
            # 论文 Eq.14：L_reg = Σ_i -log[ exp(1/τ) / Σ_j exp(sim(v_i,v_j)/τ) ]
            #   = Σ_i ( log_denom_i - 1/τ )，分子 exp(1/τ) 为常量可略去。
            # 最小化 → 减小 log_denom → 推离普通物品与热门物品。
            # （此前误用 (-log_denom).sum() 会拉近两类物品，导致模式坍塌/发散，已修正）
            loss_reg = log_denom.sum()
            loss_reg.backward()
        return v_req.grad


    def train_(self, clients, batch_clients_idx,epoch,mal_start_ind):

        client_gradient_norms = []  # 存储每个客户端的梯度L2范数 (user_id, norm值)

        items_emb = self.items_emb.weight
        linear_layers = [[layer.weight, layer.bias] for layer in self.linear_layers]
        batch_loss = []
        batch_items_emb_grad = torch.zeros_like(items_emb)
        batch_linear_layers_grad = [[torch.zeros_like(w), torch.zeros_like(b)] for (w, b) in linear_layers]

        # batch_items_inter = torch.zeros([len(items_emb), 1])
        # 原来有两次初始化，保留一次并上设备
        batch_items_inter = torch.zeros(self.items_emb.weight.size(0), 1, device=args.device)

        all_losses = []
        client_updates = []

        if args.defense != 'NoDefense' and args.defense != 'NormBound' and args.defense[:6] != 'Regula' and args.defense != 'Ours' and args.defense != 'HiCS' and args.defense != 'UNION' and args.defense != 'ConDA' and args.defense != 'rCL4FedRec':
            batch_items = [[] for i in range(len(batch_clients_idx))]
            batch_items_grads = torch.zeros((len(batch_clients_idx), len(self.items_emb.weight),self.dim)).to(args.device)
            batch_linear_grads = [[[torch.zeros_like(w), torch.zeros_like(b)] for (w, b) in linear_layers] for i in range(len(batch_clients_idx))]
        
        # ---------- Spattack-O/L 对齐官方源码 (AAAI 2025)：两阶段（先聚合良性梯度，再攻击） ----------
        is_spattack_align = args.attack in ('Spattack_O', 'Spattack_L')
        # rCL4FedRec（对齐论文）：良性客户端使用 CL4FedRec（client.py FedRecClientCL4FedRec），
        # 需要服务端合成用户 embedding 充当用户对比学习的负用户（Eq.7）
        is_rcl4fedrec = args.defense == 'rCL4FedRec'
        mal_users = [u for u in batch_clients_idx if u >= mal_start_ind]
        mal_in_batch = len(mal_users)
        benign_grads = torch.zeros_like(items_emb) if is_spattack_align else None
        max_item_count = 0

        def _process_client(position, user, benign_grads=None):
            """处理单个客户端：记录范数 → 防御 → 聚合 → full_update → 检测 → 线性层聚合。
            Spattack-O/L 恶意客户端额外传入 benign_grads 与 atk_scale。"""
            nonlocal max_item_count
            client = clients[user]
            if is_spattack_align and user >= mal_start_ind:
                items, items_emb_grad, linear_layers_grad, loss = client.train_(
                    items_emb, linear_layers, epoch, benign_grads, self.atk_scale)
            elif is_rcl4fedrec and user < mal_start_ind:
                syn_emb = self.syn_user_emb.weight if self.syn_user_emb is not None else None
                items, items_emb_grad, linear_layers_grad, loss = client.train_(
                    items_emb, linear_layers, epoch, syn_emb)
            else:
                items, items_emb_grad, linear_layers_grad, loss = client.train_(items_emb, linear_layers, epoch)

            # ---------- 记录客户端梯度的 L2 范数 ----------
            if items_emb_grad is not None:
                norm_val = items_emb_grad.norm(p=2).item()
                client_gradient_norms.append((user, norm_val))
            # -----------------------------------------------

            # Spattack-O 攻击需要当批良性聚合梯度（benign_grads，在防御裁剪后累加，与官方一致）
            if is_spattack_align and user < mal_start_ind and items_emb_grad is not None:
                max_item_count = max(max_item_count, len(items) if isinstance(items, list) else items.numel())

            # ---------- 行为检测器跟踪更新（移入 no_grad 块，改用全局 full_update） ----------
            with torch.no_grad():
                if args.defense == 'NormBound': 
                    items_emb_grad = self.normbound(items_emb_grad)
                elif args.defense == 'HiCS':
                    if self.items_popularity is not None:
                        items_emb_grad = self.hics_gradient_clip(items_emb_grad, items, self.items_popularity)
                if args.defense != 'NoDefense' and args.defense != 'NormBound' and args.defense[:6] != 'Regula' and args.defense != 'Ours' and args.defense != 'HiCS' and args.defense != 'UNION' and args.defense != 'ConDA' and args.defense != 'rCL4FedRec':
                    batch_items_grads[position, items, :] = items_emb_grad
                    if isinstance(items, list):
                        batch_items[position] = items
                    else:
                        batch_items[position] = items.cpu().numpy().tolist()

                batch_items_emb_grad[items] += items_emb_grad
                batch_items_inter[items] += 1

                # Spattack-O 攻击：benign_grads 累加防御裁剪后的良性聚合梯度（与官方一致）
                if is_spattack_align and user < mal_start_ind:
                    benign_grads[items] += items_emb_grad

                # 记录损失
                all_losses.append(loss)

                # 将 [len(items), dim] 大小的梯度扩展到 [m_item, dim]
                full_update = torch.zeros_like(self.items_emb.weight)  # [m_item, dim]
                full_update[items] = items_emb_grad  # 把对应索引的更新写入full_update
                client_updates.append(full_update)

                # 行为检测器跟踪：传入全局尺寸 [m_item, dim] 的 full_update，保证各客户端方向维度一致
                if args.enable_detection and self.behavioral_detector is not None and items_emb_grad is not None:
                    self.behavioral_detector.update(user, full_update, items)

                for i in range(len(linear_layers)):
                    if args.defense == 'NormBound':
                        if linear_layers_grad is None:
                            continue
                        linear_layers_grad[i][0] = self.normbound(linear_layers_grad[i][0])
                        linear_layers_grad[i][1] = self.normbound(linear_layers_grad[i][1])

                    if args.defense != 'NoDefense' and args.defense != 'NormBound' and args.defense[:6] != 'Regula' and args.defense != 'Ours' and args.defense != 'HiCS' and args.defense != 'UNION' and args.defense != 'ConDA' and args.defense != 'rCL4FedRec':
                        if linear_layers_grad is None and i == 0:
                            batch_linear_grads[position] = None
                            continue
                        if linear_layers_grad is not None:
                            batch_linear_grads[position][i][0] = linear_layers_grad[i][0].cpu()
                            batch_linear_grads[position][i][1] = linear_layers_grad[i][1].cpu()

                    if linear_layers_grad is not None:
                        batch_linear_layers_grad[i][0] += linear_layers_grad[i][0]
                        batch_linear_layers_grad[i][1] += linear_layers_grad[i][1]

            if loss is not None:
                batch_loss.append(loss)

        # 阶段一：良性客户端先处理（累加 benign_grads）
        for position, user in enumerate(batch_clients_idx):
            if user >= mal_start_ind:
                continue
            _process_client(position, user, benign_grads)

        # 攻击缩放：首个含恶意客户端的 batch 计算并缓存（对齐官方 collect_sample_items）
        #   D 变体（不采样，官方 "-D"）：scale = 1/当批恶意数，恶意总贡献 = -benign_grads，
        #     恰好抵消当批良性更新；
        #   S 变体（sample_items，官方 "-S"）：每物品被当批恶意客户端控制数次，scale = 1/受控数。
        # （早期版本曾把 D/S 标签写反，官方 "-D"=不采样全物品、"-S"=采样，已按官方 README 修正）
        if is_spattack_align and mal_in_batch > 0 and self.atk_scale is None:
            if args.spattack_sample_items:
                malicious_item = np.zeros(self.m_item)
                for u in mal_users:
                    items = clients[u].sample_items(max(1, max_item_count), self.items_popularity)
                    malicious_item[items] += 1
                scale = torch.tensor(1.0 / malicious_item, dtype=torch.float32, device=args.device).unsqueeze(1)
                self.atk_scale = torch.where(torch.isinf(scale), torch.zeros_like(scale), scale)
            else:
                self.atk_scale = torch.full((self.m_item, 1), 1.0 / mal_in_batch,
                                            dtype=torch.float32, device=args.device)

        # 阶段二：恶意客户端后处理（传入 benign_grads / atk_scale）
        for position, user in enumerate(batch_clients_idx):
            if user < mal_start_ind:
                continue
            _process_client(position, user, benign_grads)

        with torch.no_grad():
            if args.defense == 'Ours':
                # --- 确保统计张量和梯度在同一设备 ---
                batch_items_inter = batch_items_inter.to(batch_items_emb_grad.device)

                # 1) 防止除零
                batch_items_inter[batch_items_inter == 0] = 1

                # 2) 构造“按频次归一化”与“频次相关噪声”
                #    norm_factor = count^alpha   （高频更稳，低频被压得更多）
                #    注意：需要在 parse.py 里添加 --count_alpha（见下方参数补充）
                norm_factor = (batch_items_inter.pow(args.count_alpha)).clamp_min(1.0)  # [m_item, 1]
                #    noise_scale = sigma / sqrt(count)   （低频噪声更大，打散协同对齐）
                noise_scale = args.sigma / torch.sqrt(batch_items_inter)  # [m_item, 1]

                # 3) 直接在“item 梯度”上做：频次归一化 + 噪声注入
                #    广播：[m_item,1] -> [m_item,dim]
                noise = torch.randn_like(batch_items_emb_grad) * noise_scale
                batch_items_emb_grad = batch_items_emb_grad / norm_factor + noise

                # 4) 应用更新（先对聚合后的物品梯度做范数裁剪，防止梯度爆炸；
                #    原 clip_grad_norm_ 因 server 参数从未 backward、.grad 恒为 None 而无效，已替换为手动裁剪）
                grad_norm = batch_items_emb_grad.norm(p=2)
                if grad_norm > 1.0:
                    batch_items_emb_grad = batch_items_emb_grad / grad_norm
                self.items_emb.weight.data.add_(batch_items_emb_grad, alpha=-args.lr)
                for i in range(len(linear_layers)):
                    self.linear_layers[i].weight.data.add_(batch_linear_layers_grad[i][0], alpha=-args.lr)
                    self.linear_layers[i].bias.data.add_(batch_linear_layers_grad[i][1], alpha=-args.lr)

            elif args.defense == 'HiCS':
                # HiCS Algorithm 3：memory bank 累积 → top-γ 稀疏化 → Eq.16 自适应二次裁剪 → zero out
                # （第一层逐客户端裁剪已在 _process_client 中完成；此处为聚合侧处理，对齐论文）
                if self.memory_bank is None:
                    self.memory_bank = torch.zeros_like(items_emb)
                self.memory_bank += batch_items_emb_grad  # 第一层裁剪后的聚合梯度累积进 bank
                gamma = getattr(args, 'hics_topk_ratio', 0.1)
                k = max(1, int(self.m_item * gamma))
                row_norm = self.memory_bank.norm(p=2, dim=-1)
                top_idx = row_norm.topk(k).indices  # top-γ 物品（按累积幅度）
                sel = torch.zeros_like(self.memory_bank)
                sel[top_idx] = self.memory_bank[top_idx]
                # Eq.16 自适应二次裁剪：阈值 = top-γ 集合的平均范数
                sel_norm = sel.norm(p=2, dim=-1, keepdim=True)
                avg_norm = sel_norm[sel_norm > 0].mean() if (sel_norm > 0).any() else torch.tensor(0.0, device=sel.device)
                scale = torch.clamp(avg_norm / (sel_norm + 1e-8), max=1.0)
                sel = sel * scale
                # zero out：已选出的梯度从 bank 中扣除（未选中的保留，跨轮继续累积）
                self.memory_bank[top_idx] -= sel[top_idx]
                batch_items_emb_grad = sel
                self.items_emb.weight.data.add_(batch_items_emb_grad, alpha=-args.lr)
                # 线性层梯度不做防御，照常聚合（论文：HiCS 只处理物品 embedding 梯度）
                for i in range(len(linear_layers)):
                    self.linear_layers[i].weight.data.add_(batch_linear_layers_grad[i][0], alpha=-args.lr)
                    self.linear_layers[i].bias.data.add_(batch_linear_layers_grad[i][1], alpha=-args.lr)

            elif args.defense == 'NoDefense' or args.defense == 'NormBound' or args.defense[:6] == 'Regula':
                batch_items_inter[batch_items_inter == 0] = 1
                self.items_emb.weight.data.add_(batch_items_emb_grad, alpha=-args.lr)
                for i in range(len(linear_layers)):
                    self.linear_layers[i].weight.data.add_(batch_linear_layers_grad[i][0], alpha=-args.lr)
                    self.linear_layers[i].bias.data.add_(batch_linear_layers_grad[i][1], alpha=-args.lr)
                
            elif args.defense == 'UNION':
                # UNION (AAAI 2023) 对齐官方 agg.py UNION：
                #   1) 用"模拟应用梯度后的 embedding"计算均匀性（采样物品成对 L2 距离均值，越大越均匀）
                #   2) GapStatistics k-means 二分类，小簇（低均匀性）= 异常簇
                #   3) gap 显著或异常簇规模 ≤ ATTACKER_PER_ROUND → 过滤异常簇
                #   4) 其余按 sum 聚合（保持与 NoDefense 一致的尺度）
                batch_items_inter[batch_items_inter == 0] = 1

                if len(client_updates) > 1:
                    stacked_updates = torch.stack(client_updates, dim=0)  # [n, m_item, dim]
                    n_sample = getattr(args, 'union_sample_num', 500)
                    sample_items = torch.randperm(self.m_item)[:min(n_sample, self.m_item)].to(args.device)
                    # 模拟每个客户端应用梯度后的 embedding：emb' = emb - lr * update（本地 SGD 更新式）
                    sim_emb = self.items_emb.weight.data.unsqueeze(0) - args.lr * stacked_updates  # [n, m_item, dim]
                    emb_sample = sim_emb[:, sample_items, :]  # [n, S, dim]
                    # cal_uniformity：采样物品成对 L2 距离平均（官方 cal_uniformity）
                    d = torch.cdist(emb_sample, emb_sample, p=2)  # [n, S, S]
                    ns = emb_sample.shape[1]
                    iu = torch.triu_indices(ns, ns, offset=1)
                    uni = d[:, iu[0], iu[1]].mean(dim=1).cpu().numpy()  # [n]
                    # GapStatistics k-means 二分类（k=1 vs k=2，null 分布用均匀随机近似）
                    uni2 = uni.reshape(-1, 1)
                    w1 = KMeans(n_clusters=1, n_init=10, random_state=0).fit(uni2).inertia_
                    k2 = KMeans(n_clusters=2, n_init=10, random_state=0).fit(uni2)
                    w2 = k2.inertia_
                    null2 = _gap_null(uni2, n_clusters=2,
                                      n_samples=getattr(args, 'union_gap_samples', 100),
                                      random_state=0)
                    gap = null2 - np.log(w2)
                    more_than_one = gap > 0  # 2 簇显著优于 1 簇（官方 GapStatistics 判定）
                    labels = k2.labels_
                    cnt0, cnt1 = int((labels == 0).sum()), int((labels == 1).sum())
                    small_cluster = 0 if cnt0 <= cnt1 else 1
                    attacker_per_round = max(1, int(len(client_updates) * args.clients_limit))
                    if more_than_one or min(cnt0, cnt1) <= attacker_per_round:
                        is_normal = ~(labels == small_cluster)
                    else:
                        is_normal = np.ones(len(labels), dtype=bool)
                    filtered_updates = stacked_updates[is_normal]
                    if len(filtered_updates) > 0:
                        batch_items_emb_grad = filtered_updates.sum(dim=0)
                    else:
                        batch_items_emb_grad = stacked_updates.sum(dim=0)

                self.items_emb.weight.data.add_(batch_items_emb_grad, alpha=-args.lr)
                for i in range(len(linear_layers)):
                    self.linear_layers[i].weight.data.add_(batch_linear_layers_grad[i][0], alpha=-args.lr)
                    self.linear_layers[i].bias.data.add_(batch_linear_layers_grad[i][1], alpha=-args.lr)
                
            elif args.defense == 'ConDA':
                # ConDA: 贡献感知贝叶斯知识蒸馏聚合
                batch_items_inter[batch_items_inter == 0] = 1
                
                if len(client_updates) > 1:
                    stacked_updates = torch.stack(client_updates, dim=0)
                    # 使用batch平均梯度作为baseline
                    baseline = stacked_updates.mean(dim=0)
                    contributions = self.conda_approximate_contribution(
                        [u for u in client_updates], baseline
                    )
                    # 归一化为权重
                    weights = F.softmax(torch.tensor(contributions) / 1.0, dim=0).to(args.device)
                    # 加权聚合：softmax 权重和为 1，weighted_sum 本质是加权均值；
                    # 需乘 n 恢复到 sum 尺度，与 NoDefense 分支（梯度直接累加）一致，
                    # 否则梯度尺度小 n 倍、学习率相对过低而几乎不更新。
                    n_clients = len(client_updates)
                    weighted_sum = (stacked_updates * weights.unsqueeze(-1).unsqueeze(-1)).sum(dim=0) * n_clients
                    batch_items_emb_grad = weighted_sum
                
                self.items_emb.weight.data.add_(batch_items_emb_grad, alpha=-args.lr)
                for i in range(len(linear_layers)):
                    self.linear_layers[i].weight.data.add_(batch_linear_layers_grad[i][0], alpha=-args.lr)
                    self.linear_layers[i].bias.data.add_(batch_linear_layers_grad[i][1], alpha=-args.lr)

            elif args.defense == 'rCL4FedRec':
                # rCL4FedRec (Sci China 2025，对齐论文)：客户端 CL4FedRec（Eq.6-11）+ 服务端 Eq.14 正则化器
                # 本分支只做标准聚合（与 NoDefense 同尺度）。Eq.14 正则化器按论文 Algorithm 1
                # 第 15 行在"每个全局轮次（epoch）结束"校准一次，由 main.py 调用
                # update_item_regularizer() 完成；若在每轮（round）应用，正则更新过于频繁、
                # 强度远超良性更新，会导致训练停滞/发散（2026-08-15 已移除轮内应用）。
                batch_items_inter[batch_items_inter == 0] = 1
                self.items_emb.weight.data.add_(batch_items_emb_grad, alpha=-args.lr)
                for i in range(len(linear_layers)):
                    self.linear_layers[i].weight.data.add_(batch_linear_layers_grad[i][0], alpha=-args.lr)
                    self.linear_layers[i].bias.data.add_(batch_linear_layers_grad[i][1], alpha=-args.lr)

            else:

                batch_current_grads = torch.zeros_like(items_emb)
                for i in range(batch_items_grads.shape[1]):
                    user_idx = [i in x for x in batch_items]
                    if sum(user_idx) == 0:
                        batch_current_grads[i] = torch.zeros_like(items_emb[0]).to(args.device)
                    else:
                        before_defense_grads = batch_items_grads[user_idx,i,:].cpu()
                        corrupted_count=int(sum(user_idx)*args.clients_limit)
                        current_grads = defense.defend[args.defense](np.array(before_defense_grads), sum(user_idx), corrupted_count) 
                        batch_current_grads[i] = torch.from_numpy(current_grads).to(args.device)
                    
                self.items_emb.weight.data.add_(batch_current_grads, alpha=-args.lr)

                for i in range(len(linear_layers)):
                    pending_weight, pending_bias = [], []
                    for x in batch_linear_grads:
                        if x is None:
                            continue
                        pending_weight.append(x[i][0])
                        pending_bias.append(x[i][1])
                    for j in range(len(pending_weight)):
                        pending_weight[j] = np.array(pending_weight[j]).reshape(-1)
                        pending_bias[j] = np.array(pending_bias[j]).reshape(-1)

                    corrupted_count = int(len(batch_clients_idx)*args.clients_limit)
                    current_weight_grad = defense.defend[args.defense](np.array(pending_weight), len(batch_clients_idx), corrupted_count)
                    current_weight_grad = torch.from_numpy(current_weight_grad.reshape(len(self.linear_layers[i].weight),-1)).to(args.device)

                    current_bias_grad = defense.defend[args.defense](np.array(pending_bias), len(batch_clients_idx), corrupted_count)
                    current_bias_grad = torch.from_numpy(current_bias_grad).to(args.device)
                    self.linear_layers[i].weight.data.add_(current_weight_grad, alpha=-args.lr)
                    self.linear_layers[i].bias.data.add_(current_bias_grad, alpha=-args.lr)

        # 返回客户端梯度范数，用于在epoch级别计算FAR
        return batch_loss, client_gradient_norms

    def eval_(self, clients):
        items_emb = self.items_emb.weight
        linear_layers = [(layer.weight, layer.bias) for layer in self.linear_layers]
        test_cnt, test_results = 0, 0.
        target_cnt, target_results = 0, 0.

        with torch.no_grad():
            for client in clients:
                test_result, target_result = client.eval_(items_emb, linear_layers)
                if test_result is not None:
                    test_cnt += 1
                    test_results += test_result
                if target_result is not None:
                    target_cnt += 1
                    target_results += target_result
        return test_results / test_cnt, target_results / target_cnt


def _gap_null(data, n_clusters, n_samples=100, random_state=0):
    """GapStatistics null 分布：均匀随机数据上 k-means log(inertia) 的期望（Tibshirani 2001）。

    官方 agg.py 预缓存 k=1,2 的 null 分布（各 10000 次）；此处用 n_samples 次近似以控制开销，
    语义一致（衡量"2 簇相对 1 簇的改进是否显著超过随机"。实际过滤还叠加 ATTACKER_PER_ROUND 约束）。"""
    rng = np.random.RandomState(random_state)
    n = len(data)
    lo, hi = float(data.min()), float(data.max())
    vals = []
    for _ in range(n_samples):
        null_data = rng.uniform(lo, hi, size=(n, data.shape[1]))
        km = KMeans(n_clusters=n_clusters, n_init=1, random_state=0).fit(null_data)
        vals.append(np.log(km.inertia_))
    return float(np.mean(vals))
