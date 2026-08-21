"""View B: Spectral anomaly detection.

Detects anomalous graph structure changes via spectral decomposition
of the user-item bipartite graph Laplacian.
"""
import numpy as np
from .base import BaseDetector


class SpectralDetector(BaseDetector):
    """Detect anomalies in the spectral domain.
    
    Monitors the eigenvalue distribution of the user-item bipartite
    graph Laplacian. Poisoning attacks (especially fake user injection)
    create detectable shifts in the spectral gap and eigenvalue spacing.
    """
    
    def __init__(self, n_eigenvalues=20):
        super().__init__()
        self.n_eigenvalues = n_eigenvalues
        self.baseline_eigenvalues = None
        self.baseline_spectral_gap = None
    
    def fit(self, graph_builder):
        """Establish baseline spectrum from the clean graph."""
        eigenvalues = graph_builder.build_laplacian(self.n_eigenvalues)
        self.baseline_eigenvalues = eigenvalues.copy()
        
        # Spectral gap: gap between consecutive eigenvalues
        if len(eigenvalues) > 3:
            gaps = np.diff(eigenvalues[1:])  # skip 0
            self.baseline_spectral_gap = gaps.mean() if len(gaps) > 0 else 0.0
        else:
            self.baseline_spectral_gap = 0.0
        
        self.is_fitted = True
        return self

    def predict(self, graph_builder):
        """Compute anomaly score from current spectrum vs baseline.
        
        Three signals combined:
        1. Spectral gap shift: |current_gap - baseline_gap|
        2. Eigenvalue distribution shift: Earth Mover's Distance approximation
        3. Energy concentration change: changes in top-K eigenvalue fraction
        """
        if not self.is_fitted:
            raise RuntimeError("Detector not fitted. Call fit() first.")
        
        current_eigenvalues = graph_builder.build_laplacian(self.n_eigenvalues)
        
        # 1. Spectral gap shift
        if len(current_eigenvalues) > 3:
            gaps = np.diff(current_eigenvalues[1:])
            current_gap = gaps.mean() if len(gaps) > 0 else 0.0
        else:
            current_gap = 0.0
        gap_shift = abs(current_gap - self.baseline_spectral_gap)
        gap_anomaly = min(gap_shift / (self.baseline_spectral_gap + 1e-8), 1.0)
        
        # 2. Eigenvalue distribution shift (KL divergence approximation)
        min_len = min(len(current_eigenvalues), len(self.baseline_eigenvalues))
        base_dist = self.baseline_eigenvalues[:min_len] / (self.baseline_eigenvalues[:min_len].sum() + 1e-8)
        curr_dist = current_eigenvalues[:min_len] / (current_eigenvalues[:min_len].sum() + 1e-8)
        kl_div = np.sum(curr_dist * np.log((curr_dist + 1e-10) / (base_dist + 1e-10)))
        kl_anomaly = min(kl_div * 10, 1.0)  # scale factor applied
        
        # 3. Energy concentration change
        k = max(1, len(current_eigenvalues) // 4)
        base_energy_topk = self.baseline_eigenvalues[:k].sum() / (self.baseline_eigenvalues.sum() + 1e-8)
        curr_energy_topk = current_eigenvalues[:k].sum() / (current_eigenvalues.sum() + 1e-8)
        energy_shift = abs(curr_energy_topk - base_energy_topk)
        energy_anomaly = min(energy_shift * 5, 1.0)
        
        # Combined score (weighted average)
        combined_score = 0.4 * gap_anomaly + 0.3 * kl_anomaly + 0.3 * energy_anomaly
        
        return combined_score
