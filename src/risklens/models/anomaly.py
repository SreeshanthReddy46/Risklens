from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from risklens.utils.config import load_yaml


@dataclass
class IsolationAnomalyDetector:
    """
    Layer 3a Unsupervised Anomaly Detector (Isolation Forest).
    Fits on normal transactions and outputs normalized outlier scores in [0, 1].
    """

    config_path: str = "configs/models/anomaly.yaml"
    scaler: RobustScaler = field(init=False)
    model: IsolationForest = field(init=False)
    min_raw: float = field(init=False, default=-0.2)
    max_raw: float = field(init=False, default=0.2)

    def __post_init__(self) -> None:
        cfg = load_yaml(self.config_path)["isolation_forest"]
        self.scaler = RobustScaler()
        self.model = IsolationForest(
            n_estimators=int(cfg.get("n_estimators", 200)),
            max_samples=float(cfg.get("max_samples", 0.5)),
            contamination=float(cfg.get("contamination", 0.035)),
            random_state=int(cfg.get("random_state", 42)),
            n_jobs=int(cfg.get("n_jobs", -1)),
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> IsolationAnomalyDetector:
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
        # Fit exclusively on legitimate patterns when labels are provided
        fit_data = X_clean[y == 0] if (y is not None and (y == 0).sum() > 50) else X_clean
        scaled = self.scaler.fit_transform(fit_data)
        self.model.fit(scaled)

        # Higher negative decision_function => more anomalous
        raw_anomaly = -self.model.decision_function(scaled)
        self.min_raw = float(np.percentile(raw_anomaly, 1))
        self.max_raw = float(np.percentile(raw_anomaly, 99.5))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
        scaled = self.scaler.transform(X_clean)
        raw_anomaly = -self.model.decision_function(scaled)
        denom = max(self.max_raw - self.min_raw, 1e-6)
        norm = (raw_anomaly - self.min_raw) / denom
        return np.clip(norm, 0.0, 1.0)