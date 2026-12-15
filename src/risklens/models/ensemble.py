from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression


@dataclass
class StackedFraudEnsemble:
    """
    Layer 6 Stacked Meta-Learner combining out-of-sample predictions from:
    - Layer 2: LightGBM supervised probability
    - Layer 3a: Isolation Forest anomaly score
    - Layer 3b: Autoencoder reconstruction score
    - Layer 4: Sequence Transformer probability
    - Layer 5: Graph/Mule-ring risk score
    """

    meta_clf: LogisticRegression = field(init=False)
    layer_names: list[str] = field(
        default_factory=lambda: [
            "lgbm_prob",
            "iforest_score",
            "autoencoder_score",
            "sequence_prob",
            "graph_prob",
        ]
    )

    def __post_init__(self) -> None:
        self.meta_clf = LogisticRegression(C=1.0, max_iter=300, random_state=42)

    @staticmethod
    def _build_meta_matrix(layer_scores: dict[str, np.ndarray], keys: list[str]) -> np.ndarray:
        cols: list[np.ndarray] = []
        for k in keys:
            arr = np.asarray(layer_scores[k], dtype=np.float64)
            clipped = np.clip(arr, 1e-5, 1.0 - 1e-5)
            # Include both bounded score and log-odds for well-conditioned linear stacking
            cols.append(clipped)
            cols.append(logit(clipped))
        return np.column_stack(cols)

    def fit(self, val_layer_scores: dict[str, np.ndarray], y_val: np.ndarray) -> StackedFraudEnsemble:
        meta_X = self._build_meta_matrix(val_layer_scores, self.layer_names)
        self.meta_clf.fit(meta_X, y_val)
        return self

    def predict_proba(self, layer_scores: dict[str, np.ndarray]) -> np.ndarray:
        meta_X = self._build_meta_matrix(layer_scores, self.layer_names)
        return self.meta_clf.predict_proba(meta_X)[:, 1]