"""Detection module for FedRec poisoning attack detection.

Provides multi-view graph anomaly detection:
- View A: Subgraph structure anomaly detection
- View B: Spectral anomaly detection
- View C: Behavioral time-series anomaly detection
- Fusion: Multi-view fusion
"""
from .base import GraphBuilder, BaseDetector
from .subgraph_detector import SubgraphFeatureExtractor, SubgraphAnomalyDetector
from .spectral_detector import SpectralDetector
from .behavioral_detector import BehavioralDetector
from .fusion import MultiViewFusion
