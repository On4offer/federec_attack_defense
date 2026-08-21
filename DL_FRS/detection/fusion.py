"""Multi-view fusion for anomaly detection.

Combines three views (subgraph, spectral, behavioral) into
a single anomaly score with weighted fusion + consistency penalty.
"""
import numpy as np


class MultiViewFusion:
    """Fuse anomaly scores from multiple views.
    
    Fusion strategy:
        final_score = sum(w_i * s_i) + penalty * consistency_penalty
    where consistency_penalty penalizes disagreement between views,
    giving a higher final score when multiple views agree on a client.
    """
    
    def __init__(self, subgraph_weight=0.4, spectral_weight=0.3, behavioral_weight=0.3):
        self.weights = {
            'subgraph': subgraph_weight,
            'spectral': spectral_weight,
            'behavioral': behavioral_weight,
        }
    
    def fuse(self, subgraph_scores, spectral_score, behavioral_scores,
             n_users, malicious_start_idx, be_client_ids):
        """Compute fused anomaly scores.
        
        Args:
            subgraph_scores: np.ndarray of shape (n_users,) from SubgraphAnomalyDetector
            spectral_score: float from SpectralDetector (global graph-level)
            behavioral_scores: dict {client_idx: score} from BehavioralDetector
            n_users: total number of users (normal + malicious)
            malicious_start_idx: index where malicious clients start
            be_client_ids: list of client IDs tracked by behavioral detector
        
        Returns:
            dict: {user_id: fused_score}, dict: {user_id: {view: score}}
        """
        n_total = n_users
        normal_count = malicious_start_idx
        malicious_count = n_total - normal_count
        
        # Normalize subgraph scores to per-user
        subgraph_per_user = {}
        for uid in range(n_total):
            if uid < len(subgraph_scores):
                subgraph_per_user[uid] = float(subgraph_scores[uid])
            else:
                subgraph_per_user[uid] = 0.5  # default
        
        # 谱信号是全局图级异常（标量），与子图视图同源于静态用户-物品图，
        # 因此并入子图权重作为整体偏置，避免给所有用户分发相同分数造成无区分度。
        # 谱异常（>0.6）时对每个用户统一上调基线。
        spectral_bias = 0.1 if float(spectral_score) > 0.6 else 0.0
        w_sub = self.weights['subgraph'] + self.weights['spectral']
        w_beh = self.weights['behavioral']
        
        # Behavioral scores already per-user
        behavioral_per_user = {uid: behavioral_scores.get(uid, 0.5)
                               for uid in be_client_ids}
        
        # For clients not in behavioral history, use 0.5
        for uid in range(n_total):
            if uid not in behavioral_per_user:
                behavioral_per_user[uid] = 0.5
        
        # Fuse
        fused = {}
        view_scores = {}
        for uid in range(n_total):
            s = subgraph_per_user.get(uid, 0.5) * w_sub + \
                behavioral_per_user.get(uid, 0.5) * w_beh + \
                spectral_bias
            fused[uid] = float(min(s, 1.0))
            view_scores[uid] = {
                'subgraph': subgraph_per_user.get(uid, 0.5),
                'spectral': float(spectral_score),
                'behavioral': behavioral_per_user.get(uid, 0.5),
            }
        
        # Consistency bonus: if multiple views agree on high anomaly, boost score
        for uid in range(n_total):
            views = view_scores[uid]
            high_views = sum(1 for v in views.values() if v > 0.6)
            if high_views >= 2:
                fused[uid] = min(fused[uid] * 1.2, 1.0)
        
        return fused, view_scores
    
    def threshold(self, fused_scores, contamination=0.1):
        """Determine threshold for anomaly classification using top-K rule."""
        scores = list(fused_scores.values())
        thresh = np.percentile(scores, 100 * (1 - contamination))
        return thresh
