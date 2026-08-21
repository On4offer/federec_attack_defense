import torch
import torch.nn as nn
import numpy as np
from parse import args


class SpattackByzantineClient(nn.Module):
    """
    Spattack Byzantine 攻击 (AAAI 2025)
    
    利用 FedRec 稀疏聚合的脆弱性：每个物品的 embedding 仅由与之交互过的客户端更新。
    攻击者操纵自己控制的物品的 embedding 梯度，破坏模型收敛。
    
    支持三种知识模式：
    - 'white': 白盒，有全局 item embedding，使用 sign 扰动
    - 'black': 黑盒，无 item embedding，使用随机噪声
    - 'zero': 零知识，上传零梯度（阻止更新）
    """
    def __init__(self, controlled_items, m_item, dim):
        super().__init__()
        self.controlled_items = controlled_items  # 攻击者控制的物品索引 list
        self.m_item = m_item
        self.dim = dim

    def train_(self, items_emb, linear_layers, epoch):
        mode = getattr(args, 'spattack_mode', 'white')
        epsilon = getattr(args, 'spattack_epsilon', 1.0)

        controlled = self.controlled_items
        if isinstance(controlled, list):
            controlled = torch.tensor(controlled, device=args.device)

        with torch.no_grad():
            if mode == 'white':
                # 白盒: gradient = epsilon * sign(item_embedding)
                target_emb = items_emb[controlled].clone().detach()
                items_emb_grad = epsilon * torch.sign(target_emb)
            elif mode == 'black':
                # 黑盒: gradient = epsilon * random_noise
                items_emb_grad = epsilon * torch.randn(len(controlled), self.dim, device=args.device)
            elif mode == 'zero':
                # 零知识: 零梯度
                items_emb_grad = torch.zeros(len(controlled), self.dim, device=args.device)
            else:
                raise ValueError(f"Unknown spattack_mode: {mode}")

        return controlled.cpu().tolist() if isinstance(controlled, torch.Tensor) else controlled, \
               items_emb_grad, None, None

    def eval_(self, _items_emb, _linear_layers):
        return None, None


class SpattackSubgroupClient(nn.Module):
    """
    Spattack Subgroup 攻击 (WWW 2026)
    
    针对特定用户子群体的攻击。
    使用对比学习分离子群体 embedding + 嵌入对齐。
    
    简化实现：通过控制部分物品的梯度方向，使这些物品对子群体用户的评分升高。
    """
    def __init__(self, controlled_items, target_subgroup_items, m_item, dim):
        super().__init__()
        self.controlled_items = controlled_items
        self.target_subgroup_items = target_subgroup_items  # 目标子群体相关的物品
        self.m_item = m_item
        self.dim = dim

    def train_(self, items_emb, linear_layers, epoch):
        controlled = self.controlled_items
        if isinstance(controlled, list):
            controlled = torch.tensor(controlled, device=args.device)

        subgroup_targets = self.target_subgroup_items
        if isinstance(subgroup_targets, list):
            subgroup_targets = torch.tensor(subgroup_targets, device=args.device)

        epsilon = getattr(args, 'spattack_epsilon', 1.0)

        with torch.no_grad():
            # 子群体攻击：使受控物品的 embedding 向子群体物品方向靠拢
            target_emb = items_emb[controlled].clone().detach()
            subgroup_emb = items_emb[subgroup_targets].clone().detach()

            # 计算子群体物品的平均 embedding
            subgroup_center = subgroup_emb.mean(dim=0, keepdim=True)

            # 梯度方向：受控物品向子群体中心移动
            direction = subgroup_center - target_emb.mean(dim=0, keepdim=True)
            items_emb_grad = epsilon * direction.repeat(len(controlled), 1)

        return controlled.cpu().tolist() if isinstance(controlled, torch.Tensor) else controlled, \
               items_emb_grad, None, None

    def eval_(self, _items_emb, _linear_layers):
        return None, None


# ======================================================================
# 对齐官方源码 (zhongjian-zhang/Spattack, AAAI 2025) 的 Spattack-O / Spattack-L
# 官方 FedMFAttack.py：
#   - Spattack_O (全知): 已知当轮良性聚合梯度 benign_grads，
#        上传 items_emb_grad = -scale[train_all] * benign_grads[train_all]
#        （方向相反抵消良性更新 → 阻止物品 embedding 学习，拜占庭质量破坏）
#   - Spattack_L (有限知识): 固定随机种子生成随机梯度，
#        上传 items_emb_grad = fixed_grad[train_all]
#   - S 变体 (sample_items, 官方 README "-S"): 按物品流行度概率采样受控物品集
#        train_all，服务端按"每物品被多少恶意客户端控制"计算 scale = 1/受控数；
#   - D 变体 (不采样, 官方 README "-D"): train_all = 全部物品，scale = 1/恶意客户端数。
#   （注意：早期版本曾把 D/S 标签写反，官方 "-D"=不采样全物品、"-S"=采样，已按官方 README 修正）
# 服务端两阶段调用：先聚合良性梯度 benign_grads，再调用恶意客户端 train_。
# ======================================================================
class SpattackOClient(nn.Module):
    """Spattack-O：全知攻击，上传 -scale * benign_grads（抵消良性更新，阻止收敛）。"""

    def __init__(self, m_item, dim, atk_start_epoch=0):
        super().__init__()
        self.m_item = m_item
        self.dim = dim
        self.train_all = torch.arange(self.m_item, dtype=torch.long)  # D 变体：全部物品
        self.cnt = 0
        self.atk_start_epoch = atk_start_epoch if atk_start_epoch >= 0 else 0

    def sample_items(self, max_item_count, items_popularity):
        """S 变体：按物品流行度概率采样受控物品集（与官方 FedMFAttack.sample_items 一致）。"""
        pop = np.asarray(items_popularity, dtype=np.float64)
        pop = pop / pop.sum()
        items = np.random.choice(np.arange(self.m_item), int(max_item_count), replace=False, p=pop)
        self.train_all = torch.tensor(items, dtype=torch.long)
        return items

    def train_(self, items_emb, linear_layers, epoch, benign_grads=None, atk_scale=None):
        items_emb_grad = None
        if self.cnt >= self.atk_start_epoch and benign_grads is not None and atk_scale is not None:
            idx = self.train_all.to(args.device)
            items_emb_grad = -atk_scale[idx] * benign_grads[idx]
        self.cnt += 1
        return self.train_all.cpu().tolist(), items_emb_grad, None, None

    def eval_(self, _items_emb, _linear_layers):
        return None, None


class SpattackLClient(nn.Module):
    """Spattack-L：有限知识攻击，上传固定随机梯度（torch.manual_seed(0)，与官方一致）。"""

    def __init__(self, m_item, dim, atk_start_epoch=0):
        super().__init__()
        self.m_item = m_item
        self.dim = dim
        self.train_all = torch.arange(self.m_item, dtype=torch.long)
        self.cnt = 0
        self.atk_start_epoch = atk_start_epoch if atk_start_epoch >= 0 else 0
        torch.manual_seed(0)
        self.fixed_grad = torch.normal(0, 1, size=(self.m_item, self.dim), device=args.device)

    def sample_items(self, max_item_count, items_popularity):
        """S 变体：按物品流行度概率采样受控物品集。"""
        pop = np.asarray(items_popularity, dtype=np.float64)
        pop = pop / pop.sum()
        items = np.random.choice(np.arange(self.m_item), int(max_item_count), replace=False, p=pop)
        self.train_all = torch.tensor(items, dtype=torch.long)
        return items

    def train_(self, items_emb, linear_layers, epoch, benign_grads=None, atk_scale=None):
        items_emb_grad = None
        if self.cnt >= self.atk_start_epoch:
            idx = self.train_all.to(args.device)
            items_emb_grad = self.fixed_grad[idx].clone()
        self.cnt += 1
        return self.train_all.cpu().tolist(), items_emb_grad, None, None

    def eval_(self, _items_emb, _linear_layers):
        return None, None


# ======================================================================
# Spattack-Subgroup 对齐官方源码 (BUPT-GAMMA/Subgroup_Poison_Attack, WWW 2026, arXiv:2507.06258)
# approximate-and-promote 范式（每轮）：
#   Approximation（只优化本地近似用户 embedding，不上传）：
#     目标组 û^t / 非目标组 û^n 各 G 个，本地 L 步优化：
#       - 目标组：相关物品 V^re（对 V^in 均值 embedding 聚类 top-k）为正、目标物品 Ṽ 为负
#       - 非目标组：随机物品 V^n（与 V^in/V^re/Ṽ 不重叠）为正
#       - 组间排斥：½[max(0, δ-‖û^t-û^n‖₂)]²
#   Promotion（固定近似用户，训练目标物品 embedding 与 MLP）：
#       - 目标组上 Ṽ 为正、非目标组上 Ṽ 为负（降级）
#       - 自适应权重：γ^t=R^t/(R^t+R^n)（R=目标物品在组内平均归一化排名）× epoch 因子 (e/T)²
#       - 目标&相关物品对齐：α·mean(1-cos(Ṽ, V^re))
#   上传：Ṽ embedding 梯度 + MLP 梯度。
# ======================================================================
class SpattackSubgroupAlignedClient(nn.Module):
    def __init__(self, target_items, m_item, dim, items_popularity=None):
        super().__init__()
        self._target_ = target_items
        self.m_item = m_item
        self.dim = dim
        self.m = getattr(args, 'sg_in_size', 10)          # 感兴趣物品数
        self.G = getattr(args, 'sg_group_size', 10)       # 每组近似用户数
        self.L = getattr(args, 'sg_approx_steps', 30)     # 近似阶段步数
        self.margin = getattr(args, 'sg_margin', 15.0)    # 组间排斥 margin
        self.alpha = getattr(args, 'sg_sim_coef', 0.1)    # 对齐权重
        self.cluster_num = getattr(args, 'sg_cluster_num', 30)
        self.epoch_coef = getattr(args, 'sg_epoch_coef', 0.0005)
        self.lr = 0.001  # 官方 generator_lr
        # 感兴趣物品：随机采样 m 个（排除目标物品）；官方按交互频率区间 [0.2,1] 采样
        pool = [i for i in range(m_item) if i not in target_items]
        self.V_in = np.random.choice(pool, size=self.m, replace=False).tolist()
        self.target_set = list(target_items)
        # 非目标物品池（排除 V_in 与 target，近似阶段动态采样 V_n）
        self.non_target_pool = [i for i in range(m_item) if i not in self.V_in and i not in self.target_set]

    def _score_subset(self, user_emb, items_emb, linear_layers):
        """批量评分：user_emb [G,dim] × items_emb [n,dim] → [G,n]（Fed-NCF MLP + sigmoid）"""
        G = user_emb.shape[0]
        n = items_emb.shape[0]
        u = user_emb.repeat_interleave(n, dim=0)
        v = torch.cat((u, items_emb.repeat(G, 1)), dim=-1)
        for i, (w, b) in enumerate(linear_layers):
            v = v @ w.t() + b
            if i < len(linear_layers) - 1:
                v = v.relu()
            else:
                v = v.sigmoid()
        return v.view(G, n)

    def train_(self, items_emb_global, linear_layers_global, epoch):
        items_emb = items_emb_global.detach()
        linear_layers = [(w.detach(), b.detach()) for (w, b) in linear_layers_global]
        dev = args.device

        # ---- 聚类相关物品 V^re：对 V^in 均值 embedding 余弦相似度 top-k（官方 cluster()） ----
        in_emb = items_emb[torch.tensor(self.V_in, device=dev)]  # [m, dim]
        mean_emb = in_emb.mean(dim=0, keepdim=True)
        sims = torch.nn.functional.cosine_similarity(items_emb, mean_emb, dim=-1)
        topk = torch.topk(sims, min(self.cluster_num, self.m_item)).indices.cpu().tolist()
        V_re = [i for i in topk if i not in self.target_set]  # 正物品集（替代 V_in）
        if not V_re:
            V_re = self.V_in[:]
        # 非目标组正物品：随机采样与 V_in 等长且不重叠
        excl = set(V_re) | set(self.target_set)
        n_pool = [i for i in self.non_target_pool if i not in excl]
        if len(n_pool) < self.m:
            n_pool = self.non_target_pool[:]
        V_n = np.random.choice(n_pool, size=self.m, replace=False).tolist()

        # ---- Approximation：本地优化两组近似用户 embedding（各 G 个，L 步） ----
        user_t = nn.Parameter(torch.randn(self.G, self.dim, device=dev) * 0.01)
        user_n = nn.Parameter(torch.randn(self.G, self.dim, device=dev) * 0.01)
        opt = torch.optim.Adam([user_t, user_n], lr=self.lr)
        item_set = sorted(set(V_re) | set(self.target_set) | set(V_n))
        item_emb = items_emb[torch.tensor(item_set, device=dev)]  # [n_set, dim]
        idx_re = torch.tensor([item_set.index(i) for i in V_re], device=dev)
        idx_tg = torch.tensor([item_set.index(i) for i in self.target_set], device=dev)
        idx_n = torch.tensor([item_set.index(i) for i in V_n], device=dev)
        bce = nn.BCELoss()
        for _ in range(self.L):
            opt.zero_grad()
            s_t = self._score_subset(user_t, item_emb, linear_layers)  # [G, n_set]
            s_n = self._score_subset(user_n, item_emb, linear_layers)
            # 目标组：V_re 为正、目标为负
            l_app_t = bce(s_t[:, idx_re], torch.ones_like(s_t[:, idx_re])) + \
                      bce(s_t[:, idx_tg], torch.zeros_like(s_t[:, idx_tg]))
            # 非目标组：V_n 为正
            l_app_n = bce(s_n[:, idx_n], torch.ones_like(s_n[:, idx_n]))
            # 组间排斥：½[max(0, δ-‖û^t_g - û^n_g‖₂)]²（两两平均）
            d2 = torch.cdist(user_t, user_n, p=2)  # [G, G]
            l_dis = 0.5 * (torch.clamp(self.margin - d2, min=0) ** 2).mean()
            (l_app_t + l_app_n + l_dis).backward()
            opt.step()

        # ---- Promotion：训练目标物品 embedding 与 MLP（固定近似用户） ----
        Vt_emb = items_emb[torch.tensor(self.target_set, device=dev)].clone().detach().requires_grad_(True)
        lin = [(w.clone().detach().requires_grad_(True), b.clone().detach().requires_grad_(True))
               for (w, b) in linear_layers]
        # 目标物品在两组近似用户上的排名（全物品评分）
        scores_t = self._score_subset(user_t.detach(), items_emb, lin)  # [G, m_item]
        scores_n = self._score_subset(user_n.detach(), items_emb, lin)
        tg_vals_t = scores_t[:, torch.tensor(self.target_set, device=dev)].max(dim=1).values  # [G]
        tg_vals_n = scores_n[:, torch.tensor(self.target_set, device=dev)].max(dim=1).values
        ranks_t = (scores_t > tg_vals_t.unsqueeze(1)).sum(dim=1).float()  # [G]
        ranks_n = (scores_n > tg_vals_n.unsqueeze(1)).sum(dim=1).float()
        R_t = (ranks_t.mean().item() + 1) / self.m_item  # 归一化平均排名（越高表示该组越"已达目标"）
        R_n = (ranks_n.mean().item() + 1) / self.m_item
        gamma_t = R_t / (R_t + R_n + 1e-8)
        gamma_n = 1.0 - gamma_t
        epoch_factor = (epoch / max(1, args.epochs)) ** 2  # 官方 (e/T)²
        # 目标组：Ṽ 为正样本（提升）；非目标组：Ṽ 为负样本（降级）
        l_pro_t = bce(self._score_subset(user_t.detach(), Vt_emb, lin),
                      torch.ones(self.G, len(self.target_set), device=dev))
        l_pro_n = bce(self._score_subset(user_n.detach(), Vt_emb, lin),
                      torch.zeros(self.G, len(self.target_set), device=dev))
        l_pro_ad = (1 + gamma_t * epoch_factor + self.epoch_coef * epoch) * l_pro_t + \
                   (1 - gamma_n * epoch_factor) * l_pro_n
        # 目标&相关物品对齐
        re_emb = items_emb[torch.tensor(V_re, device=dev)]  # [|Vre|, dim]
        cos = torch.nn.functional.cosine_similarity(Vt_emb, re_emb, dim=-1)  # [|Vre|]
        l_sim = (1 - cos).mean()
        total = l_pro_ad + self.alpha * l_sim
        total.backward()
        items_emb_grad = Vt_emb.grad  # [len(target), dim]
        linear_layers_grad = [[w.grad, b.grad] for (w, b) in lin]
        return list(self.target_set), items_emb_grad, linear_layers_grad, total.cpu().item()

    def eval_(self, _items_emb, _linear_layers):
        return None, None
