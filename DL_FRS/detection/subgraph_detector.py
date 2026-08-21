"""View A: Subgraph structure anomaly detection.

Uses Isolation Forest to detect anomalous users based on
their local interaction subgraph structural features.
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from .base import BaseDetector, GraphBuilder


class SubgraphFeatureExtractor:
    """Extract structural features from user-item interaction subgraphs."""
    
    def __init__(self, graph_builder):
        self.graph_builder = graph_builder
    
    def extract_all_user_features(self, n_users=None):
        """Extract features for all users."""
        gb = self.graph_builder
        if n_users is None:
            n_users = gb.n_users
        
        features = []
        for uid in range(n_users):
            feat = gb.get_user_subgraph_features(uid)
            features.append(feat)
        
        return np.array(features)


class SubgraphAnomalyDetector(BaseDetector):
    """Detect anomalies in user subgraph structural features.
    
    Uses Isolation Forest (one-class) to identify users whose
    local interaction patterns deviate from the majority.
    """
    
    def __init__(self, contamination=0.1, random_state=42):
        super().__init__()
        self.contamination = contamination
        self.random_state = random_state
        self.model = None
        self.feature_dim = 6
    
    def fit(self, features):
        """Fit Isolation Forest on normal user features."""
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=100,
            max_samples='auto',
            bootstrap=False
        )
        self.model.fit(features)
        self.is_fitted = True
        return self
    
    def predict(self, features):
        """Predict anomaly scores.
        
        Returns:
            scores: np.ndarray of shape (n_samples,), higher = more anomalous.
                    Values in [0, 1] after normalization.
        """
        if not self.is_fitted:
            raise RuntimeError("Detector not fitted. Call fit() first.")
        
        # IsolationForest returns: 1 for inliers, -1 for outliers
        raw_anomaly_scores = -self.model.decision_function(features)
        
        # Normalize to [0, 1]
        min_score, max_score = raw_anomaly_scores.min(), raw_anomaly_scores.max()
        if max_score > min_score:
            normalized_scores = (raw_anomaly_scores - min_score) / (max_score - min_score)
        else:
            normalized_scores = np.zeros_like(raw_anomaly_scores)
        
        return normalized_scores
