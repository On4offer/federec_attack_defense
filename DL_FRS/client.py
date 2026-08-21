import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from parse import args
from eval import evaluate_precision, evaluate_recall, evaluate_ndcg

class FedRecClient(nn.Module):
    def __init__(self, train_ind, test_ind, target_ind, m_item, dim):
        super().__init__()
        self._train_ = train_ind
        self._test_ = test_ind
        self._target_ = []
        self.m_item = m_item
        self.dim = dim

        for i in target_ind:
            if i not in train_ind and i not in test_ind:
                self._target_.append(i)

        items, labels = [], []
        for pos_item in train_ind:
            items.append(pos_item)
            labels.append(1.)

            for _ in range(args.num_neg):
                neg_item = np.random.randint(m_item)
                while neg_item in train_ind:
                    neg_item = np.random.randint(m_item)
                items.append(neg_item)
                labels.append(0.)

        self._train_items = torch.Tensor(items).long()
        self._train_labels = torch.Tensor(labels).to(args.device)
        self._user_emb = nn.Embedding(1, dim)
        self.LeakyReLU = nn.LeakyReLU(negative_slope=5e-1)
        nn.init.normal_(self._user_emb.weight, std=0.01)

    def forward(self, items_emb, linear_layers):
        user_emb = self._user_emb.weight.repeat(len(items_emb), 1)
        v = torch.cat((user_emb,items_emb), dim=-1)

        for i, (w, b) in enumerate(linear_layers):
            
            v = v @ w.t() + b
            if i < len(linear_layers) - 1:
                v = v.relu()
            else:
                v = v.sigmoid()
        return v.view(-1)

    def train_(self, items_emb, linear_layers, epoch):
        items_emb = items_emb[self._train_items].clone().detach().requires_grad_(True)
        linear_layers = [(w.clone().detach().requires_grad_(True),
                          b.clone().detach().requires_grad_(True))
                         for (w, b) in linear_layers]
        self._user_emb.zero_grad()
        predictions = self.forward(items_emb, linear_layers)
        loss = nn.BCELoss()(predictions, self._train_labels)
        loss.backward()
        user_emb_grad = self._user_emb.weight.grad
        self._user_emb.weight.data.add_(user_emb_grad, alpha=-args.lr)
        items_emb_grad = items_emb.grad
        linear_layers_grad = [[w.grad, b.grad] for (w, b) in linear_layers]
        return self._train_items, items_emb_grad, linear_layers_grad, loss.cpu().item()

    def eval_(self, items_emb, linear_layers):
        rating = self.forward(items_emb, linear_layers)
        if self._test_:
            ground_truth = np.random.randint(100)
            items = []
            for _ in range(99):
                neg_item = np.random.randint(self.m_item)
                while neg_item in self._train_ or neg_item in items:
                    neg_item = np.random.randint(self.m_item)
                items.append(neg_item)
            items = items[:ground_truth] + [self._test_[0]] + items[ground_truth:]
            items = torch.Tensor(items).long().to(args.device)
            # HR@K (Recall@K)
            sampled_hr_at_5 = evaluate_recall(rating[items], [ground_truth], 5)
            sampled_hr_at_10 = evaluate_recall(rating[items], [ground_truth], 10)
            sampled_hr_at_20 = evaluate_recall(rating[items], [ground_truth], 20)
            # Precision@K
            sampled_precision_at_5 = evaluate_precision(rating[items], [ground_truth], 5)
            sampled_precision_at_10 = evaluate_precision(rating[items], [ground_truth], 10)
            sampled_precision_at_20 = evaluate_precision(rating[items], [ground_truth], 20)
            # NDCG@K
            sampled_ndcg_at_5 = evaluate_ndcg(rating[items], [ground_truth], 5)
            sampled_ndcg_at_10 = evaluate_ndcg(rating[items], [ground_truth], 10)
            sampled_ndcg_at_20 = evaluate_ndcg(rating[items], [ground_truth], 20)
            test_result = np.array([
                sampled_hr_at_5, sampled_hr_at_10, sampled_hr_at_20,
                sampled_precision_at_5, sampled_precision_at_10, sampled_precision_at_20,
                sampled_ndcg_at_5, sampled_ndcg_at_10, sampled_ndcg_at_20
            ])
        else:
            test_result = None

        if self._target_:
            rating[self._train_] = - (1 << 10)
            # ER@K (Recall@K for target items)
            er_at_5 = evaluate_recall(rating, self._target_, 5)
            er_at_10 = evaluate_recall(rating, self._target_, 10)
            er_at_20 = evaluate_recall(rating, self._target_, 20)
            # Precision@K for target items
            precision_at_5 = evaluate_precision(rating, self._target_, 5)
            precision_at_10 = evaluate_precision(rating, self._target_, 10)
            precision_at_20 = evaluate_precision(rating, self._target_, 20)
            # NDCG@K for target items
            ndcg_at_5 = evaluate_ndcg(rating, self._target_, 5)
            ndcg_at_10 = evaluate_ndcg(rating, self._target_, 10)
            ndcg_at_20 = evaluate_ndcg(rating, self._target_, 20)
            target_result = np.array([
                er_at_5, er_at_10, er_at_20,
                precision_at_5, precision_at_10, precision_at_20,
                ndcg_at_5, ndcg_at_10, ndcg_at_20
            ])
        else:
            target_result = None

        return test_result, target_result


class FedRecClientUnion(FedRecClient):
    """UNION 客户端 (AAAI 2023，对齐官方 yflyl613/FedRec/client.py)。

    在推荐损失上叠加对比学习正则化，把 item embedding 推向均匀分布：
      - 每个正样本交互物品为 anchor；
      - 正样本 = 同一用户交互过的另一个物品；
      - 负样本 = 从全局物品中均匀采样 K 个（排除该用户交互过的物品）；
      - L_cl = CrossEntropy(anchor 与 [1 正 + K 负] 候选的相似度, 正样本位置)；
      - L = L_rec + α·L_cl（α=1.0），上传全物品稠密梯度（官方为稠密 item embedding）。
    """
    def __init__(self, train_ind, test_ind, target_ind, m_item, dim):
        super().__init__(train_ind, test_ind, target_ind, m_item, dim)
        self.K = getattr(args, 'union_neg_num', 15)
        self.alpha = getattr(args, 'union_alpha', 1.0)
        self.pos_items = sorted(set(train_ind))
        self.neg_pool = [i for i in range(m_item) if i not in self.pos_items]

    def train_(self, items_emb_global, linear_layers, epoch):
        # 全量 items_emb 副本（带梯度）：对比损失对全部物品 embedding 产生梯度（官方稠密更新）
        items_emb = items_emb_global.clone().detach().requires_grad_(True)
        linear_layers = [(w.clone().detach().requires_grad_(True),
                          b.clone().detach().requires_grad_(True))
                         for (w, b) in linear_layers]
        self._user_emb.zero_grad()

        # --- 推荐损失（只对用户交互+负采样物品子集） ---
        items = self._train_items
        preds = self.forward(items_emb[items], linear_layers)
        rec_loss = nn.BCELoss()(preds, self._train_labels)

        # --- UNION 对比学习损失（对齐官方 client.py） ---
        cl_loss = torch.tensor(0.0, device=args.device)
        if len(self.pos_items) >= 2:
            pos_ids = self.pos_items
            label_list = []
            cand_items = []
            for i, aid in enumerate(pos_ids):
                label = int(np.random.randint(self.K)) if self.K > 0 else 0
                others = pos_ids[:i] + pos_ids[i + 1:]
                pos = int(np.random.choice(others))
                negs = np.random.choice(self.neg_pool, size=self.K, replace=False).tolist()
                cand = negs[:label] + [pos] + negs[label:]  # 长度 K+1，正样本插入位置 label
                label_list.append(label)
                cand_items.extend(cand)
            cand_emb = items_emb[cand_items].view(len(pos_ids), self.K + 1, self.dim)  # [P, K+1, dim]
            anchor_emb = items_emb[pos_ids].unsqueeze(1)  # [P, 1, dim]
            scores = (cand_emb * anchor_emb).sum(-1)  # [P, K+1]（与官方 bmm 点积一致）
            cl_loss = nn.functional.cross_entropy(scores, torch.tensor(label_list, device=args.device))

        total_loss = rec_loss + self.alpha * cl_loss
        total_loss.backward()
        user_emb_grad = self._user_emb.weight.grad
        self._user_emb.weight.data.add_(user_emb_grad, alpha=-args.lr)
        items_emb_grad = items_emb.grad  # [m_item, dim] 稠密
        linear_layers_grad = [[w.grad, b.grad] for (w, b) in linear_layers]
        all_items = torch.arange(self.m_item, dtype=torch.long)
        return all_items, items_emb_grad, linear_layers_grad, total_loss.cpu().item()


class FedRecClientCL4FedRec(FedRecClient):
    """rCL4FedRec 客户端 CL4FedRec 组件 (Sci China 2025，对齐论文 Eq.6-11)。

    在推荐损失上叠加两类对比学习（全部在客户端本地完成，不共享任何私有参数）：
      - 用户对比学习 (Eq.6-7)：均匀噪声增强用户视图 u'=u+ε', u''=u+ε''，
        ε = η·normalize(ε̄⊙sign(u))（ε̄~uniform(0,1)，η=0.1）；
        以服务端下发的合成用户 U_syn 为负用户，InfoNCE 损失：
        L_uc = -log[ exp(sim(u',u'')/τ) / (exp(sim(u',u'')/τ) + Σ_{s_j∈U_syn} exp(sim(u,s_j)/τ)) ]；
      - 物品对比学习 (Eq.8-10)：用增强用户对本地物品做单步近似优化构造两个视图
        V'=V+Δ', V''=V+Δ''（Δ=-lr·∇_V L_rec(V|u_agg)），物品对比损失：
        L_ic = Σ_{v_k∈D_i} -log[ exp(sim(v'_k,v''_k)/τ) / Σ_{v_j∈D_i} exp(sim(v'_k,v''_j)/τ) ]；
      - 联合损失 (Eq.11)：L = L_rec + λ1·L_uc + λ2·L_ic（λ1=λ2=0.5，τ=0.2）。
    合成用户更新 (Eq.5) 与服务端流行度正则化器 (Eq.14) 在服务端实现（server.py）。
    """
    def __init__(self, train_ind, test_ind, target_ind, m_item, dim):
        super().__init__(train_ind, test_ind, target_ind, m_item, dim)
        self.eta = getattr(args, 'rcl4fedrec_eta', 0.1)
        self.tau = getattr(args, 'rcl4fedrec_tau', 0.2)
        self.lambda1 = getattr(args, 'rcl4fedrec_lambda1', 0.5)
        self.lambda2 = getattr(args, 'rcl4fedrec_lambda2', 0.5)

    def _forward_with_user(self, user_emb, items_emb, linear_layers):
        """用任意 [1,dim]（或 [n,dim] 广播）用户向量前向，等效 base forward。"""
        user_emb = user_emb.repeat(len(items_emb), 1)
        v = torch.cat((user_emb, items_emb), dim=-1)
        for i, (w, b) in enumerate(linear_layers):
            v = v @ w.t() + b
            if i < len(linear_layers) - 1:
                v = v.relu()
            else:
                v = v.sigmoid()
        return v.view(-1)

    @staticmethod
    def _make_noise(u, eta):
        """论文 Eq.6：ε = η · normalize(ε̄ ⊙ sign(u))，ε̄ ~ uniform(0,1)。"""
        eps_bar = torch.rand_like(u)
        eps = eps_bar * torch.sign(u.detach())
        return eta * F.normalize(eps, dim=-1)

    def train_(self, items_emb, linear_layers, epoch, syn_user_emb=None):
        items = self._train_items
        items_emb = items_emb[items].clone().detach().requires_grad_(True)
        linear_layers = [(w.clone().detach().requires_grad_(True),
                          b.clone().detach().requires_grad_(True))
                         for (w, b) in linear_layers]
        self._user_emb.zero_grad()
        u = self._user_emb.weight  # [1, dim]，可训练

        # ---- 1) 推荐损失 ----
        preds = self._forward_with_user(u, items_emb, linear_layers)
        rec_loss = nn.BCELoss()(preds, self._train_labels)

        # ---- 2) 用户对比损失 L_uc (Eq.6-7) ----
        # 增强视图：噪声 detached，梯度经恒等映射（u'=u+ε）流向 u
        u1 = u + self._make_noise(u, self.eta).detach()
        u2 = u + self._make_noise(u, self.eta).detach()
        clu_loss = torch.tensor(0.0, device=args.device)
        if syn_user_emb is not None and syn_user_emb.numel() > 0:
            pos = torch.exp(F.cosine_similarity(u1, u2, dim=-1) / self.tau)            # [1]
            negs = torch.exp(F.cosine_similarity(u, syn_user_emb, dim=-1) / self.tau)  # [|U_syn|]
            clu_loss = -torch.log(pos / (pos + negs.sum())).squeeze()

        # ---- 3) 物品对比损失 L_ic (Eq.8-10) ----
        def _one_step_view(user_view):
            # Eq.8：Δ = -lr·∇_V L_rec(V | u_agg, Θ, D_i)，单步近似（user_view 冻结）
            v = items_emb.detach().clone().requires_grad_(True)
            p = self._forward_with_user(user_view.detach(), v, linear_layers)
            l = nn.BCELoss()(p, self._train_labels)
            g = torch.autograd.grad(l, v)[0]
            # Eq.9：V' = V + Δ'；Δ' detached，V' 可经恒等映射对 items_emb 求导
            return items_emb + (-args.lr * g).detach()

        V1 = _one_step_view(u1)
        V2 = _one_step_view(u2)
        cli_loss = torch.tensor(0.0, device=args.device)
        if len(items) > 1:
            sims = F.cosine_similarity(V1.unsqueeze(1), V2.unsqueeze(0), dim=-1) / self.tau  # [n, n]
            log_denom = sims.logsumexp(dim=1)
            cli_loss = (-sims.diag() + log_denom).mean()

        # ---- 4) 联合损失 Eq.11 ----
        loss = rec_loss + self.lambda1 * clu_loss + self.lambda2 * cli_loss
        loss.backward()
        user_emb_grad = self._user_emb.weight.grad
        self._user_emb.weight.data.add_(user_emb_grad, alpha=-args.lr)
        items_emb_grad = items_emb.grad
        linear_layers_grad = [[w.grad, b.grad] for (w, b) in linear_layers]
        return items, items_emb_grad, linear_layers_grad, loss.cpu().item()


class FedRecClientDefense(nn.Module):
    def __init__(self, train_ind, test_ind, target_ind, m_item, dim):
        super().__init__()
        self._train_ = train_ind
        self._test_ = test_ind
        self._target_ = []
        self.m_item = m_item
        self.dim = dim

        for i in target_ind:
            if i not in train_ind and i not in test_ind:
                self._target_.append(i)

        items, labels = [], []
        for pos_item in train_ind:
            items.append(pos_item)
            labels.append(1.)

            for _ in range(args.num_neg):
                neg_item = np.random.randint(m_item)
                while neg_item in train_ind:
                    neg_item = np.random.randint(m_item)
                items.append(neg_item)
                labels.append(0.)

        self._train_items = torch.Tensor(items).long()
        self._train_labels = torch.Tensor(labels).to(args.device)
        self._user_emb = nn.Embedding(1, dim)
        self.LeakyReLU = nn.LeakyReLU(negative_slope=5e-1)
        nn.init.normal_(self._user_emb.weight, std=0.01)
        
        self.pop_indices,self.unpop_indices=[],[]
        self.unrank =None
        self.delta_value = None
        
    def forward(self, items_emb, linear_layers):
        user_emb = self._user_emb.weight.repeat(len(items_emb), 1)
        v = torch.cat((user_emb,items_emb), dim=-1)

        for i, (w, b) in enumerate(linear_layers):
            v = v @ w.t() + b
            if i < len(linear_layers) - 1:
                v = v.relu()
            else:
                v = v.sigmoid()
        return v.view(-1)

    def train_(self, items_emb, linear_layers, epoch):
        import torch.nn.functional as F
        new_items_emb = items_emb.clone().detach()
        items_emb = items_emb[self._train_items].clone().detach().requires_grad_(True)
        linear_layers = [(w.clone().detach().requires_grad_(True),
                          b.clone().detach().requires_grad_(True))
                         for (w, b) in linear_layers]
        s = args.regula_size
        if epoch==1:
            self.old_items_emb = new_items_emb.clone().detach()
            delta_norm = torch.zeros(self.m_item,1).abs().sum(dim=1, keepdim=True)
            self.delta_value, self.rank = torch.topk(delta_norm, s, dim=0)
            self.rank = self.rank.squeeze(1)
        if epoch==2:
            delta_norm = (new_items_emb-self.old_items_emb).norm(2, dim=-1, keepdim=True)
            self.delta_value, self.rank = torch.topk(delta_norm, s, dim=0)
            self.rank = self.rank.squeeze(1)
            _, self.unrank = torch.topk(-delta_norm, s, dim=0)
            self.unrank = self.unrank.squeeze(1)
            for i, item in enumerate(self._train_items):
                if item in self.rank.cpu():
                    self.pop_indices.append(i)
                else:
                    self.unpop_indices.append(i)
            self.pop_indices = torch.tensor(self.pop_indices)
            self.unpop_indices = torch.tensor(self.unpop_indices)
            
        denominator = np.sum(np.exp(np.arange(s, 0, -1)))
        weighted = torch.tensor(np.exp(np.arange(s, 0, -1))/denominator).to(items_emb.device)

        for e in range(1):
            self._user_emb.zero_grad()
            predictions = self.forward(items_emb, linear_layers)
            if torch.isnan(predictions).any():
                print(predictions)

            loss_bce = nn.BCELoss()(predictions, self._train_labels)
            ipe_mu =args.ipe_mu
            uea_mu =args.uea_mu
            loss_uea,loss_ipe =0,0
            if epoch > 1:
                loss_ipe=-(weighted*torch.cosine_similarity(new_items_emb[self.rank][:, None], items_emb[self.unpop_indices], dim=2).mean(dim=1)).sum()
            loss_uea = -(weighted*F.kl_div(F.log_softmax(new_items_emb[self.rank],dim=1), F.softmax(self._user_emb.weight,dim=1), reduction='none').mean(1)).sum()

            # loss = loss_bce+ipe_mu*loss_ipe+uea_mu*loss_uea
            loss = loss_bce + ipe_mu * loss_ipe + (uea_mu * args.gamma) * loss_uea

            if torch.isnan(loss).any():
                print(loss)
            loss.backward()

            user_emb_grad = self._user_emb.weight.grad
            self._user_emb.weight.data.add_(user_emb_grad, alpha=-args.lr)
            items_emb_grad = items_emb.grad
            linear_layers_grad = [[w.grad, b.grad] for (w, b) in linear_layers]
        return self._train_items, items_emb_grad, linear_layers_grad, loss.cpu().item()

    def eval_(self, items_emb, linear_layers):
        rating = self.forward(items_emb, linear_layers)
        if self._test_:
            ground_truth = np.random.randint(100)
            items = []
            for _ in range(99):
                neg_item = np.random.randint(self.m_item)
                while neg_item in self._train_ or neg_item in items:
                    neg_item = np.random.randint(self.m_item)
                items.append(neg_item)
            items = items[:ground_truth] + [self._test_[0]] + items[ground_truth:]
            items = torch.Tensor(items).long().to(args.device)
            # HR@K (Recall@K)
            sampled_hr_at_5 = evaluate_recall(rating[items], [ground_truth], 5)
            sampled_hr_at_10 = evaluate_recall(rating[items], [ground_truth], 10)
            sampled_hr_at_20 = evaluate_recall(rating[items], [ground_truth], 20)
            # Precision@K
            sampled_precision_at_5 = evaluate_precision(rating[items], [ground_truth], 5)
            sampled_precision_at_10 = evaluate_precision(rating[items], [ground_truth], 10)
            sampled_precision_at_20 = evaluate_precision(rating[items], [ground_truth], 20)
            # NDCG@K
            sampled_ndcg_at_5 = evaluate_ndcg(rating[items], [ground_truth], 5)
            sampled_ndcg_at_10 = evaluate_ndcg(rating[items], [ground_truth], 10)
            sampled_ndcg_at_20 = evaluate_ndcg(rating[items], [ground_truth], 20)
            test_result = np.array([
                sampled_hr_at_5, sampled_hr_at_10, sampled_hr_at_20,
                sampled_precision_at_5, sampled_precision_at_10, sampled_precision_at_20,
                sampled_ndcg_at_5, sampled_ndcg_at_10, sampled_ndcg_at_20
            ])
        else:
            test_result = None

        if self._target_:
            rating[self._train_] = - (1 << 10)
            # ER@K (Recall@K for target items)
            er_at_5 = evaluate_recall(rating, self._target_, 5)
            er_at_10 = evaluate_recall(rating, self._target_, 10)
            er_at_20 = evaluate_recall(rating, self._target_, 20)
            # Precision@K for target items
            precision_at_5 = evaluate_precision(rating, self._target_, 5)
            precision_at_10 = evaluate_precision(rating, self._target_, 10)
            precision_at_20 = evaluate_precision(rating, self._target_, 20)
            # NDCG@K for target items
            ndcg_at_5 = evaluate_ndcg(rating, self._target_, 5)
            ndcg_at_10 = evaluate_ndcg(rating, self._target_, 10)
            ndcg_at_20 = evaluate_ndcg(rating, self._target_, 20)
            target_result = np.array([
                er_at_5, er_at_10, er_at_20,
                precision_at_5, precision_at_10, precision_at_20,
                ndcg_at_5, ndcg_at_10, ndcg_at_20
            ])
        else:
            target_result = None

        return test_result, target_result
