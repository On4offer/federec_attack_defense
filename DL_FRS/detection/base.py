"""Base classes for the detection module."""
import torch
import numpy as np
from parse import args


class GraphBuilder:
    """Build and manage user-item bipartite graph from training data."""
    
    def __init__(self, m_item, all_train_ind, all_test_ind, items_popularity):
        self.m_item = m_item
        self.n_users = len(all_train_ind)
        self.items_popularity = items_popularity
        
        # Build adjacency: list of (user, item) edges
        self.user_items = all_train_ind  # user -> items
        self.item_users = [[] for _ in range(m_item)]
        for uid, items in enumerate(all_train_ind):
            for item in items:
                self.item_users[item].append(uid)
        
        # Degree arrays
        self.user_degrees = np.array([len(items) for items in all_train_ind], dtype=np.float32)
        self.item_degrees = np.array([len(users) for users in self.item_users], dtype=np.float32)

        # 预计算加速结构（避免子图特征提取时反复重建集合/矩阵）
        self.item_user_sets = [set(users) for users in self.item_users]
        self.incidence = np.zeros((self.n_users, m_item), dtype=np.float32)
        for uid, items in enumerate(all_train_ind):
            if items:
                self.incidence[uid, items] = 1.0

    def get_user_subgraph_features(self, uid):
        """Extract structural features for a single user's local subgraph."""
        items = self.user_items[uid]
        if len(items) == 0:
            return np.zeros(6)

        items_arr = np.array(items)
        d = len(items_arr)

        # 1. User degree (normalized)
        user_deg = d / max(self.user_degrees)

        # 2. Average item popularity (normalized)
        avg_item_pop = self.items_popularity[items_arr].mean() / (self.items_popularity.max() + 1e-8)

        # 3. Item degree variance
        item_deg_var = self.item_degrees[items_arr].var() / (max(self.item_degrees) + 1e-8)

        # 4. Item degree entropy
        item_deg_probs = self.item_degrees[items_arr] / (self.item_degrees[items_arr].sum() + 1e-8)
        entropy = -np.sum(item_deg_probs * np.log(item_deg_probs + 1e-10)) / np.log(d + 1)

        # 5. Ratio of unique users in item neighborhoods (overlap coefficient)
        sub_inc = self.incidence[:, items_arr]           # (n_users, d)
        unique_neighbors = int((sub_inc.sum(axis=1) > 0).sum())
        avg_deg = self.item_degrees[items_arr].mean()
        user_overlap = unique_neighbors / (d * avg_deg + 1e-8)

        # 6. Average pairwise co-occurrence of items (向量化 Jaccard)
        inter = sub_inc.T @ sub_inc                        # (d, d) 交集大小
        deg_I = self.item_degrees[items_arr]               # (d,)
        union = deg_I[:, None] + deg_I[None, :] - inter    # 并集大小
        jacc = inter / (union + 1e-8)
        cnt = d * (d - 1) // 2
        if cnt > 0:
            avg_co_occurrence = float(np.triu(jacc, 1).sum() / cnt)
        else:
            avg_co_occurrence = 0.0

        return np.array([user_deg, avg_item_pop, item_deg_var, entropy, user_overlap, avg_co_occurrence])
    
    def build_laplacian(self, n_eigenvalues=20):
        """Build normalized Laplacian and compute top eigenvalues."""
        # Create adjacency matrix (向量化构造，避免逐边 Python 循环)
        n = self.n_users + self.m_item
        rows, cols = [], []
        for uid, items in enumerate(self.user_items):
            for item in items:
                rows.append(uid)
                cols.append(self.n_users + item)
        all_rows = np.array(rows + cols, dtype=np.int64)
        all_cols = np.array(cols + rows, dtype=np.int64)

        adj = np.zeros((n, n), dtype=np.float32)
        adj[all_rows, all_cols] = 1.0
        
        # Degree matrix
        deg = adj.sum(axis=1)
        deg_inv_sqrt = np.zeros_like(deg)
        mask = deg > 1e-8
        deg_inv_sqrt[mask] = 1.0 / np.sqrt(deg[mask])
        
        # Normalized Laplacian: I - D^{-1/2} A D^{-1/2}
        laplacian = np.eye(n) - deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]
        
        # SVD-based eigenvalue decomposition (top eigenvalues only)
        # Use scipy sparse eigensolver if available
        try:
            from scipy.sparse.linalg import eigsh
            from scipy.sparse import csr_matrix
            laplacian_sparse = csr_matrix(laplacian)
            k = min(n_eigenvalues, n - 2)
            eigenvalues, _ = eigsh(laplacian_sparse, k=k, which='SM', maxiter=10000)
            eigenvalues = np.sort(eigenvalues)
        except (ImportError, ValueError):
            # Fallback to full decomposition for small graphs
            if n <= 1000:
                eigenvalues = np.sort(np.linalg.eigvalsh(laplacian))
                eigenvalues = eigenvalues[:min(n_eigenvalues, len(eigenvalues))]
            else:
                # Very large graph fallback: return zeros
                eigenvalues = np.zeros(n_eigenvalues)
        
        return eigenvalues


class BaseDetector:
    """Base class for anomaly detectors."""
    
    def __init__(self):
        self.is_fitted = False
    
    def fit(self, features):
        """Fit the detector on normal data."""
        raise NotImplementedError
    
    def predict(self, features):
        """Predict anomaly scores for each sample. Higher = more anomalous."""
        raise NotImplementedError
