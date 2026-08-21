"""View C: Behavioral time-series anomaly detection.

Tracks client update patterns across rounds to detect
abrupt changes in gradient behavior.
"""
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict
from .base import BaseDetector


class BehavioralDetector(BaseDetector):
    """Detect anomalies in client behavioral time-series.
    
    Across rounds, tracks:
    1. Gradient norm trajectory: sudden spikes/drops
    2. Gradient direction consistency: cosine similarity with rolling average
    3. Updated item set pattern: changes in which items are updated
    4. Gradient magnitude relative to peers
    """
    
    def __init__(self, window_size=5, n_items=None):
        super().__init__()
        self.window_size = window_size
        self.n_items = n_items
        
        # History tracking
        self.history = defaultdict(lambda: {
            'norms': [],           # gradient L2 norm per round
            'directions': [],      # gradient direction vectors
            'items_updated': [],   # indices of items updated
            'norm_mean': None,     # running mean of norm
            'norm_std': None,      # running std of norm
            'ema_norm': None,      # exponential moving average
        })
        
        self.baseline_stats = {}   # per-user baseline statistics
        self.round_counter = 0
        self.is_fitted = False
    
    def fit(self, clients_data):
        """Initialize behavioral baselines."""
        self.is_fitted = True
        return self
    
    def update(self, user_id, items_emb_grad, updated_items):
        """Update behavioral history for a single client.
        
        Args:
            user_id: client index
            items_emb_grad: gradient tensor for the updated items
            updated_items: list/array of item indices that were updated
        """
        if items_emb_grad is None:
            return
        
        norm = float(items_emb_grad.norm(p=2).item())
        direction = items_emb_grad.clone().detach().flatten()
        
        h = self.history[user_id]
        h['norms'].append(norm)
        h['directions'].append(direction)
        
        if isinstance(updated_items, torch.Tensor):
            updated_items = updated_items.cpu().tolist()
        h['items_updated'].append(updated_items)
        
        # Maintain window
        if len(h['norms']) > self.window_size:
            h['norms'].pop(0)
            h['directions'].pop(0)
            h['items_updated'].pop(0)
        
        # Update EMA of norm
        if h['ema_norm'] is None:
            h['ema_norm'] = norm
        else:
            h['ema_norm'] = 0.7 * h['ema_norm'] + 0.3 * norm
    
    def predict_per_user(self, user_id, global_dir=None):
        """Compute behavioral anomaly score for a single user.
        
        Args:
            user_id: client index
            global_dir: optional torch.Tensor, the batch mainstream direction
                        (mean of all clients' latest update directions).
        
        Returns:
            score in [0, 1], higher = more anomalous
        """
        h = self.history.get(user_id, {})
        norms = h.get('norms', [])
        directions = h.get('directions', [])
        items_updated = h.get('items_updated', [])
        
        if len(norms) < 2:
            return 0.0  # not enough history
        
        # 1. Norm volatility: coefficient of variation
        norm_mean = float(np.mean(norms))
        norm_std = float(np.std(norms))
        cv_anomaly = min(norm_std / (norm_mean + 1e-8), 1.0)
        
        # 2. Direction consistency: deviation from the batch mainstream direction.
        #    相比相邻轮次一致性，与主流方向的偏差能更好地区分恶意客户端
        #    （恶意客户端方向偏离多数，而良性客户端随训练漂移但彼此接近）。
        if global_dir is not None and directions:
            d = directions[-1].clone().detach().to('cpu').float()
            d = F.normalize(d.unsqueeze(0), dim=1).squeeze(0)
            sim = F.cosine_similarity(d.unsqueeze(0), global_dir.unsqueeze(0)).item()
            dir_anomaly = max(0.0, 1.0 - sim)
        elif len(directions) >= 2:
            sims = []
            for i in range(len(directions) - 1):
                d1 = directions[i].to('cpu') if isinstance(directions[i], torch.Tensor) else torch.tensor(directions[i])
                d2 = directions[i + 1].to('cpu') if isinstance(directions[i + 1], torch.Tensor) else torch.tensor(directions[i + 1])
                sim = F.cosine_similarity(d1.unsqueeze(0), d2.unsqueeze(0)).item()
                sims.append(sim)
            avg_sim = float(np.mean(sims)) if sims else 0.0
            # Low consistency (negative or near-zero cosine) → anomalous
            dir_anomaly = max(0, 1.0 - avg_sim) if avg_sim > -1 else 1.0
        else:
            dir_anomaly = 0.0
        
        # 3. Item set stability: Jaccard index between consecutive rounds
        if len(items_updated) >= 2:
            jaccards = []
            for i in range(len(items_updated) - 1):
                set_i = set(items_updated[i])
                set_j = set(items_updated[i + 1])
                intersection = set_i.intersection(set_j)
                union = set_i.union(set_j)
                jaccard = len(intersection) / (len(union) + 1e-8)
                jaccards.append(jaccard)
            avg_jaccard = float(np.mean(jaccards))
            # Low overlap → items set changed abruptly
            item_anomaly = 1.0 - avg_jaccard
        else:
            item_anomaly = 0.0
        
        # Combined score (equal weights)
        combined = 0.35 * cv_anomaly + 0.35 * dir_anomaly + 0.30 * item_anomaly
        
        return float(min(combined, 1.0))
    
    def predict(self, client_ids=None):
        """Predict anomaly scores for all or specified clients.
        
        Returns:
            dict: {user_id: anomaly_score}
        """
        if client_ids is None:
            client_ids = list(self.history.keys())
        
        # 计算 batch 主流方向：所有客户端最近一次更新方向的均值（归一化）
        # 各客户端方向均为 full_update.flatten()（维度 m_item*dim），可安全聚合
        global_dir = None
        recent_dirs = []
        for uid in client_ids:
            h = self.history.get(uid, {})
            dirs = h.get('directions', [])
            if dirs:
                d = dirs[-1].clone().detach().to('cpu').float()
                d = F.normalize(d.unsqueeze(0), dim=1).squeeze(0)
                recent_dirs.append(d)
        if recent_dirs:
            global_dir = torch.stack(recent_dirs).mean(dim=0)
            global_dir = F.normalize(global_dir.unsqueeze(0), dim=1).squeeze(0)
        
        scores = {}
        for uid in client_ids:
            scores[uid] = self.predict_per_user(uid, global_dir)
        
        return scores
    
    def reset(self):
        """Reset history for a new experiment."""
        self.history.clear()
        self.round_counter = 0
