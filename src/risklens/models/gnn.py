from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

GRAPH_STRUCTURAL_COLS = [
    "sender_out_degree",
    "receiver_in_degree",
    "pagerank_score",
    "component_size",
    "shared_device_entity_count",
    "shared_receiver_entity_count",
]


@dataclass
class GraphRiskPropagator:
    """
    Layer 5 Structural Graph & Mule-Ring Risk Model.
    Combines structural centrality features with 1-hop/2-hop neighborhood message-passing
    risk aggregations (shared devices and shared receivers) to detect coordinated mule rings.
    """

    scaler: StandardScaler = field(init=False)
    clf: LogisticRegression = field(init=False)
    device_risk_prior: dict[str, float] = field(default_factory=dict)
    receiver_risk_prior: dict[str, float] = field(default_factory=dict)
    global_prior: float = 0.035

    def __post_init__(self) -> None:
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=300, random_state=42)

    def _extract_graph_matrix(self, df: pd.DataFrame) -> np.ndarray:
        base = df[GRAPH_STRUCTURAL_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
        base["log_comp_size"] = np.log1p(base["component_size"].clip(lower=0.0))
        base["mule_ring_index"] = (
            base["shared_device_entity_count"] * 1.5 + base["shared_receiver_entity_count"]
        )

        if "device_id" in df.columns:
            dev_prior = df["device_id"].astype(str).map(
                lambda d: self.device_risk_prior.get(d, self.global_prior)
            )
        else:
            dev_prior = pd.Series(self.global_prior, index=df.index)

        if "receiver_id" in df.columns:
            rcv_prior = df["receiver_id"].astype(str).map(
                lambda r: self.receiver_risk_prior.get(r, self.global_prior)
            )
        else:
            rcv_prior = pd.Series(self.global_prior, index=df.index)

        base["neighbor_device_risk"] = dev_prior.astype(np.float64)
        base["neighbor_receiver_risk"] = rcv_prior.astype(np.float64)
        return base.to_numpy(dtype=np.float64)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> GraphRiskPropagator:
        self.global_prior = float(y.mean())
        smoothing = 15.0

        if "device_id" in df.columns:
            temp = pd.DataFrame({"dev": df["device_id"].astype(str), "y": y})
            stats = temp.groupby("dev")["y"].agg(["count", "mean"])
            smoothed = (stats["count"] * stats["mean"] + smoothing * self.global_prior) / (
                stats["count"] + smoothing
            )
            self.device_risk_prior = smoothed.to_dict()

        if "receiver_id" in df.columns:
            temp = pd.DataFrame({"rcv": df["receiver_id"].astype(str), "y": y})
            stats = temp.groupby("rcv")["y"].agg(["count", "mean"])
            smoothed = (stats["count"] * stats["mean"] + smoothing * self.global_prior) / (
                stats["count"] + smoothing
            )
            self.receiver_risk_prior = smoothed.to_dict()

        mat = self._extract_graph_matrix(df)
        scaled = self.scaler.fit_transform(mat)
        self.clf.fit(scaled, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        mat = self._extract_graph_matrix(df)
        scaled = self.scaler.transform(mat)
        return self.clf.predict_proba(scaled)[:, 1]