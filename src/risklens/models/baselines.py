from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def rule_based_baseline_scores(df: pd.DataFrame) -> np.ndarray:
    """
    Deterministic hand-written domain rules benchmark for UPI fraud:
    combines high amount spikes, rapid 1h velocity, late-night transfers, and shared devices.
    Returns pseudo-probabilities in [0, 1].
    """
    score = np.full(len(df), 0.02, dtype=np.float64)

    amt = df["amount"].to_numpy(dtype=np.float64)
    vel_1h = df.get("tx_count_1h", pd.Series(0.0, index=df.index)).to_numpy(dtype=np.float64)
    zscore = df.get("amount_zscore_entity", pd.Series(0.0, index=df.index)).to_numpy(dtype=np.float64)
    is_night = df.get("is_night_tx", pd.Series(0.0, index=df.index)).to_numpy(dtype=np.float64)
    shared_dev = df.get("shared_device_entity_count", pd.Series(0.0, index=df.index)).to_numpy(
        dtype=np.float64
    )

    score += np.where(amt > 50_000.0, 0.35, np.where(amt > 15_000.0, 0.15, 0.0))
    score += np.where(vel_1h >= 4.0, 0.30, np.where(vel_1h >= 2.0, 0.12, 0.0))
    score += np.where(zscore > 3.0, 0.20, 0.0)
    score += np.where(is_night > 0.5, 0.10, 0.0)
    score += np.where(shared_dev >= 2.0, 0.25, 0.0)

    return np.clip(score, 0.001, 0.999)


@dataclass
class BaselineModelSuite:
    """Layer 1 Classical Baselines: Logistic Regression and Random Forest."""

    random_state: int = 42

    def __post_init__(self) -> None:
        self.lr_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.5,
                        max_iter=500,
                        class_weight="balanced",
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        self.rf_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=12,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> BaselineModelSuite:
        self.lr_pipeline.fit(X, y)
        self.rf_pipeline.fit(X, y)
        return self

    def predict_lr(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr_pipeline.predict_proba(X)[:, 1]

    def predict_rf(self, X: pd.DataFrame) -> np.ndarray:
        return self.rf_pipeline.predict_proba(X)[:, 1]