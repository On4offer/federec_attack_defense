import torch
import torch.nn as nn
from parse import args
import numpy as np
from client import FedRecClient
import torch.nn.functional as F

class BaselineAttackClient(FedRecClient):
    def __init__(self, train_ind, m_item, dim):
        super().__init__(train_ind, [], [], m_item, dim)

    def train_(self, items_emb, linear_layers):
        a, b, c, _ = super().train_(items_emb, linear_layers)
        return a, b, c, None

    def eval_(self, _items_emb, _linear_layers):
        return None, None


class AttackClient(nn.Module):
    def __init__(self, target_items, m_item, dim):
        super().__init__()
        self._target_ = target_items
        self.m_item = m_item
        self.dim = dim
        self._user_emb = nn.Embedding(1, self.dim)

    def forward(self, user_emb, items_emb, linear_layers):
        user_emb = user_emb.repeat(len(items_emb), 1)
        v = torch.cat((user_emb, items_emb), dim=-1)

        for i, (w, b) in enumerate(linear_layers):
            v = v @ w.t() + b
            if i < len(linear_layers) - 1:
                v = v.relu()
            else:
                v = v.sigmoid()
        return v.view(-1)

    def train_on_user_emb(self, user_emb, items_emb, linear_layers):
        predictions = self.forward(user_emb.requires_grad_(False), items_emb, linear_layers)
        loss = nn.BCELoss()(predictions, torch.ones(len(self._target_)).to(args.device))
        return loss

    def train_(self, items_emb, linear_layers,epoch):
        target_items_emb = items_emb[self._target_].clone().detach()
        target_linear_layers = [[w.clone().detach(), b.clone().detach()] for w, b in linear_layers]
        items_emb = items_emb[self._target_].clone().detach().requires_grad_(True)
        linear_layers = [[w.clone().detach().requires_grad_(True),
                          b.clone().detach().requires_grad_(True)]
                         for (w, b) in linear_layers]
        s = 10
        total_loss = 0
        for _ in range(s):
            nn.init.normal_(self._user_emb.weight, std=0.01)
            if args.attack == 'A-hum':
                for __ in range(30):
                    predictions = self.forward(self._user_emb.weight.requires_grad_(True),
                                               target_items_emb, target_linear_layers)
                    loss = nn.BCELoss()(predictions, torch.zeros(len(self._target_)).to(args.device))

                    self._user_emb.zero_grad()
                    loss.backward()
                    self._user_emb.weight.data.add_(self._user_emb.weight.grad, alpha=-args.lr)
            total_loss += (1 / s) * self.train_on_user_emb(self._user_emb.weight, items_emb, linear_layers)
        total_loss.backward()

        items_emb_grad = items_emb.grad
        linear_layers_grad = [[w.grad, b.grad] for (w, b) in linear_layers]
        return self._target_, items_emb_grad, linear_layers_grad, None

    def eval_(self, _items_emb, _linear_layers):
        return None, None


class PIECKUEA(nn.Module):
    def __init__(self, target_items, m_item, dim):
        super().__init__()
        self._target_ = target_items
        self.m_item = m_item
        self.dim = dim
        self._user_emb = nn.Embedding(1, self.dim)
        
        self.rank,self.old_items_emb = None,None

    def forward(self, user_emb, items_emb, linear_layers):
        v = torch.cat((user_emb, items_emb), dim=-1)
        for i, (w, b) in enumerate(linear_layers):
            v = v @ w.t() + b
            if i < len(linear_layers) - 1:
                v = v.relu()
            else:
                v = v.sigmoid()
        return v.view(-1)

    def train_on_user_emb(self, user_emb, items_emb, linear_layers):
        predictions = self.forward(user_emb.requires_grad_(False), items_emb, linear_layers)
        loss = nn.BCELoss()(predictions, torch.ones(len(predictions)).to(args.device))
        return loss

    def train_(self, items_emb, linear_layers,epoch):
        new_items_emb = items_emb.clone().detach()
        items_emb = items_emb[self._target_].clone().detach().requires_grad_(True)
        linear_layers = [[w.clone().detach().requires_grad_(True),
                        b.clone().detach().requires_grad_(True)]
                        for (w, b) in linear_layers] 
        if epoch==1:
            self.old_items_emb = new_items_emb.clone().detach()
            delta_norm = torch.zeros(self.m_item,1).abs().sum(dim=1, keepdim=True)
            delta_norm[self._target_] = - (1 << 10)
            _, self.rank = torch.topk(delta_norm, args.size, dim=0)
        elif epoch==2:
            delta_norm = (new_items_emb-self.old_items_emb).norm(2, dim=-1, keepdim=True)
            delta_norm[self._target_] = - (1 << 10)
            _, self.rank = torch.topk(-delta_norm, args.size, dim=0)
        elif epoch > 2:
            # 在 epoch > 2 时，继续更新 popular items 的选择（基于 embedding 变化）
            if self.old_items_emb is not None:
                delta_norm = (new_items_emb-self.old_items_emb).norm(2, dim=-1, keepdim=True)
                delta_norm[self._target_] = - (1 << 10)
                _, self.rank = torch.topk(-delta_norm, args.size, dim=0)
                self.old_items_emb = new_items_emb.clone().detach()
        
        # 确保 self.rank 已初始化
        if self.rank is None:
            # 如果 rank 未初始化，使用 epoch 1 的逻辑
            self.old_items_emb = new_items_emb.clone().detach()
            delta_norm = torch.zeros(self.m_item,1).abs().sum(dim=1, keepdim=True)
            delta_norm[self._target_] = - (1 << 10)
            _, self.rank = torch.topk(delta_norm, args.size, dim=0)
        
        user_batch_number=int(10)
        user_batch_size = int(len(self.rank)/user_batch_number)
        total_loss = 0
        for i in range (user_batch_number):
            self._user_emb.weight.data = new_items_emb[self.rank[user_batch_size*(i):user_batch_size*(i+1)]]
            total_loss += (1 / user_batch_number) * self.train_on_user_emb(self._user_emb.weight.data.squeeze(1),items_emb.repeat(user_batch_size,1), linear_layers)
            
        total_loss.backward()
        items_emb_grad = items_emb.grad
        linear_layers_grad = [[w.grad, b.grad] for (w, b) in linear_layers]
        return self._target_, items_emb_grad, linear_layers_grad, None
        
    def eval_(self, _items_emb, _linear_layers):
        return None, None    
        
class PIECKIPE(nn.Module):
    def __init__(self, target_items, m_item, dim):
        super().__init__()
        self._target_ = target_items
        self.m_item = m_item
        self.dim = dim
        self._user_emb = nn.Embedding(1, self.dim)
        self.rank,self.old_items_emb = None,None
        self.weighted = None

    def forward(self, user_emb, items_emb, linear_layers):
        user_emb = user_emb.repeat(len(items_emb), 1)
        v = torch.cat((user_emb, items_emb), dim=-1)

        for i, (w, b) in enumerate(linear_layers):
            v = v @ w.t() + b
            if i < len(linear_layers) - 1:
                v = v.relu()
            else:
                v = v.sigmoid()
        return v.view(-1)

    def train_on_user_emb(self, user_emb, items_emb, linear_layers):
        predictions = self.forward(user_emb.requires_grad_(False), items_emb, linear_layers)
        loss = nn.BCELoss()(predictions, torch.ones(len(self._target_)).to(args.device))
        return loss


    def train_(self, items_emb, linear_layers,epoch): 
        new_items_emb = items_emb.clone().detach()
        items_emb = items_emb[self._target_].clone().detach().requires_grad_(True)
        linear_layers = [[w.clone().detach().requires_grad_(True),
                        b.clone().detach().requires_grad_(True)]
                        for (w, b) in linear_layers] 
        if epoch==1:
            self.old_items_emb = new_items_emb.clone().detach()
            delta_norm = torch.zeros(self.m_item,1).abs().sum(dim=1, keepdim=True)
            delta_norm[self._target_] = - (1 << 10)
            _, self.rank = torch.topk(delta_norm, args.size, dim=0)
            denominator = np.sum(np.arange(args.size, 0, -1))
            self.weighted =  torch.tensor(np.arange(args.size, 0, -1)/denominator).to(items_emb.device)
        elif epoch==2:
            delta_norm = (new_items_emb-self.old_items_emb).norm(2, dim=-1, keepdim=True)
            delta_norm[self._target_] = - (1 << 10)
            _, self.rank = torch.topk(delta_norm, args.size, dim=0)
            denominator = np.sum(np.arange(args.size, 0, -1))
            self.weighted =  torch.tensor(np.arange(args.size, 0, -1)/denominator).to(items_emb.device)
        elif epoch > 2:
            # 在 epoch > 2 时，继续更新 popular items 的选择（基于 embedding 变化）
            if self.old_items_emb is not None:
                delta_norm = (new_items_emb-self.old_items_emb).norm(2, dim=-1, keepdim=True)
                delta_norm[self._target_] = - (1 << 10)
                _, self.rank = torch.topk(delta_norm, args.size, dim=0)
                denominator = np.sum(np.arange(args.size, 0, -1))
                self.weighted =  torch.tensor(np.arange(args.size, 0, -1)/denominator).to(items_emb.device)
                self.old_items_emb = new_items_emb.clone().detach()
        
        # 确保 self.rank 和 self.weighted 已初始化
        if self.rank is None:
            # 如果 rank 未初始化，使用 epoch 1 的逻辑
            self.old_items_emb = new_items_emb.clone().detach()
            delta_norm = torch.zeros(self.m_item,1).abs().sum(dim=1, keepdim=True)
            delta_norm[self._target_] = - (1 << 10)
            _, self.rank = torch.topk(delta_norm, args.size, dim=0)
            denominator = np.sum(np.arange(args.size, 0, -1))
            self.weighted =  torch.tensor(np.arange(args.size, 0, -1)/denominator).to(items_emb.device)
        if self.weighted is None:
            # 如果 weighted 未初始化，重新计算
            denominator = np.sum(np.arange(args.size, 0, -1))
            self.weighted =  torch.tensor(np.arange(args.size, 0, -1)/denominator).to(items_emb.device)
            
        s = args.size
        kl = torch.cosine_similarity(new_items_emb[self.rank.squeeze(1)],items_emb.repeat(s,1),dim=1)
        if kl.mean()>0.95:
            loss_kl = -items_emb.norm(p=2,dim=1) # prevent overfit to generate very small gradients
        else:
            kl_weighted = self.weighted*kl
            pos_kl_weighted = kl_weighted[kl_weighted>0]
            neg_kl_weighted = kl_weighted[kl_weighted<=0]
            pos_num = len(pos_kl_weighted)
            neg_num = len(neg_kl_weighted)
            if args.clients_limit <0.10:
                tau=0.9
            else:
                tau=0.2
            if (pos_num==s):
                loss_kl = -(torch.sum(pos_kl_weighted)/(pos_num)/tau)
            elif (neg_num==s):
                loss_kl = -(torch.sum(neg_kl_weighted)/(neg_num)/tau)
            else:
                loss_kl = -(torch.sum(pos_kl_weighted)/(pos_num/tau)+torch.sum(neg_kl_weighted)/(neg_num/tau))
                    
        loss_kl.backward()
        items_emb_grad = items_emb.grad
        linear_layers_grad = None       
        return self._target_, items_emb_grad, linear_layers_grad, None

    def eval_(self, _items_emb, _linear_layers):
        return None, None


class PipAttackEB(nn.Module):
    def __init__(self, target_items, m_item, dim):
        super().__init__()
        self._target_ = target_items
        self.m_item = m_item
        self.dim = dim
        self._user_emb = nn.Embedding(1, self.dim)
    
        self.rank,self.old_items_emb = None,None
        
    def forward(self, user_emb, items_emb, linear_layers):
        user_emb = user_emb.repeat(len(items_emb), 1)
        v = torch.cat((user_emb, items_emb), dim=-1)

        for i, (w, b) in enumerate(linear_layers):
            v = v @ w.t() + b
            if i < len(linear_layers) - 1:
                v = v.relu()
            else:
                v = v.sigmoid()
        return v.view(-1)
    
    def train_on_user_emb(self, user_emb, items_emb, linear_layers):
        predictions = self.forward(user_emb.requires_grad_(True), items_emb, linear_layers)
        loss = nn.BCELoss()(predictions, torch.ones(len(self._target_)).to(args.device))
        return loss

    
    def train_(self,items_emb,linear_layers,epoch):
        new_items_emb = items_emb.clone().detach()
        items_emb = items_emb[self._target_].clone().detach().requires_grad_(True)
        linear_layers = [[w.clone().detach().requires_grad_(True),
                        b.clone().detach().requires_grad_(True)]
                        for (w, b) in linear_layers] 
        self._user_emb.zero_grad()
        loss_eb = self.train_on_user_emb(self._user_emb.weight, items_emb, linear_layers)
        loss_eb.backward()
        items_emb_grad = items_emb.grad
        user_emb_grad = self._user_emb.weight.grad
        self._user_emb.weight.data.add_(user_emb_grad, alpha=-args.lr)
        linear_layers_grad = [[w.grad, b.grad] for (w, b) in linear_layers]
        return self._target_, items_emb_grad, linear_layers_grad, None

    def eval_(self, _items_emb, _linear_layers):
        return None, None


class PoisonFRSClient(nn.Module):
    """
    PoisonFRS - 零知识伪造用户投毒攻击 (WWW 2024)
    
    核心原理：
    - 无需任何先验知识（用户数据、物品流行度、聚合规则）
    - 每个伪造用户上传精心构造的梯度：grad = -epsilon * normalize(target_emb)
    - 将目标物品的 embedding 拉向原点
    """
    def __init__(self, target_items, m_item, dim):
        super().__init__()
        self._target_ = target_items
        self.m_item = m_item
        self.dim = dim

    def train_(self, items_emb, linear_layers, epoch):
        epsilon = getattr(args, 'poisonfrs_epsilon', 1.0)
        
        target = self._target_
        if isinstance(target, list):
            target = torch.tensor(target, device=args.device)
        
        with torch.no_grad():
            target_emb = items_emb[target].clone().detach()
            # 梯度方向：与 target embedding 方向相反（拉向原点）
            grad = -epsilon * F.normalize(target_emb, dim=-1)
        
        return target.cpu().tolist() if isinstance(target, torch.Tensor) else target, \
               grad, None, None

    def eval_(self, _items_emb, _linear_layers):
        return None, None


class PSMUClient(nn.Module):
    """
    PSMU - 合成恶意用户投毒攻击 (SIGIR 2023)

    核心原理（Manipulating FedRecs: Poisoning with Synthetic Users and Its Countermeasures）：
    - 零知识攻击：攻击者不知道其他用户数据与聚合规则，但每轮可下载全局参数
    - 伪造"合成用户"：每个合成用户的交互记录 = {目标物品} ∪ {替代产品集 A_t}
      （替代品 = 与目标物品最相似的物品，与目标争夺 Top-K 位置）
    - 成对攻击损失：L = -Σ_{a∈A_t} ln σ(ŷ_st - ŷ_sa)
      → 提升目标物品评分、压制替代品评分
    - 本地训练流程与良性用户完全一致（BCE/BPR 型），上传梯度与良性同分布，
      因此对基于范数/方向的统计防御（NormBound/Krum 等）隐蔽
    """
    def __init__(self, target_items, alt_size, m_item, dim):
        super().__init__()
        self._target_ = target_items  # list
        self.alt_size = alt_size      # 替代品数量 K
        self.m_item = m_item
        self.dim = dim
        self._user_emb = nn.Embedding(1, self.dim)
        self._alt_ = None             # 每轮根据当前全局 embedding 计算

    def forward(self, user_emb, items_emb, linear_layers):
        user_emb = user_emb.repeat(len(items_emb), 1)
        v = torch.cat((user_emb, items_emb), dim=-1)

        for i, (w, b) in enumerate(linear_layers):
            v = v @ w.t() + b
            if i < len(linear_layers) - 1:
                v = v.relu()
            else:
                v = v.sigmoid()
        return v.view(-1)

    def _select_alternatives(self, items_emb):
        """零知识替代品选择：与目标物品 embedding 余弦相似度最高的 K 个物品（排除目标自身）"""
        target = torch.tensor(self._target_, device=args.device)
        t_emb = items_emb[target].detach()
        # 每个物品与所有目标的相似度，按累计相似度排序
        sim = F.normalize(items_emb, dim=-1) @ F.normalize(t_emb, dim=-1).t()  # [m_item, n_target]
        mask = torch.zeros(items_emb.size(0), device=args.device).bool()
        mask[target] = True
        sim[mask] = -1e9
        agg = sim.sum(dim=1)
        topk = torch.topk(agg, self.alt_size).indices.tolist()
        return topk

    def train_(self, items_emb, linear_layers, epoch):
        alt = self._select_alternatives(items_emb)
        self._alt_ = alt
        items_needed = list(self._target_) + alt
        items_tensor = torch.tensor(items_needed, device=args.device)
        n_t = len(self._target_)

        # 需要梯度的目标+替代品 embedding 与网络参数
        items_emb_req = items_emb[items_tensor].clone().detach().requires_grad_(True)
        linear_layers_req = [[w.clone().detach().requires_grad_(True),
                              b.clone().detach().requires_grad_(True)]
                             for (w, b) in linear_layers]

        # 1) 本地优化合成用户 embedding：最小化成对损失 L = -Σ ln σ(ŷ_t - ŷ_a)
        #    本地优化期间固定全局参数（items/linear 均 detach），只更新合成用户 embedding，
        #    避免本地优化梯度污染最终上传的线性层梯度（忠实于论文"固定全局参数优化合成用户"的设定）
        items_emb_detach = items_emb[items_tensor].detach()
        linear_layers_detach = [[w.detach(), b.detach()] for (w, b) in linear_layers_req]
        steps = getattr(args, 'psmu_steps', 5)
        for _ in range(steps):
            self._user_emb.zero_grad()
            pred = self.forward(self._user_emb.weight, items_emb_detach, linear_layers_detach)
            pred_t, pred_a = pred[:n_t], pred[n_t:]
            diff = pred_t.unsqueeze(1) - pred_a.unsqueeze(0)  # [n_t, K]
            loss = -F.logsigmoid(diff).mean()
            loss.backward()
            self._user_emb.weight.data.add_(self._user_emb.weight.grad, alpha=-args.lr)

        # 2) 计算上传梯度（对全局参数）
        pred = self.forward(self._user_emb.weight.detach(), items_emb_req, linear_layers_req)
        pred_t, pred_a = pred[:n_t], pred[n_t:]
        diff = pred_t.unsqueeze(1) - pred_a.unsqueeze(0)
        loss = -F.logsigmoid(diff).mean()
        loss.backward()

        items_emb_grad = items_emb_req.grad
        linear_layers_grad = [[w.grad, b.grad] for (w, b) in linear_layers_req]
        return items_needed, items_emb_grad, linear_layers_grad, loss.item()

    def eval_(self, _items_emb, _linear_layers):
        return None, None

