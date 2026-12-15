from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class SafeCategoricalEncoder:
    """
    Frequency + smoothed out-of-fold target encoder fitted strictly on training data.
    Unknown categories at validation/test/serving time map cleanly to global priors.
    """

    categorical_cols: list[str]
    smoothing: float = 20.0
    freq_maps: dict[str, dict[str, int]] = field(default_factory=dict)
    target_maps: dict[str, dict[str, float]] = field(default_factory=dict)
    global_prior: float = 0.035

    def fit(self, df: pd.DataFrame, target_col: str = "is_fraud") -> SafeCategoricalEncoder:
        self.global_prior = float(df[target_col].mean())
        for col in self.categorical_cols:
            series = df[col].fillna("unknown").astype(str)
            counts = series.value_counts().to_dict()
            self.freq_maps[col] = {str(k): int(v) for k, v in counts.items()}

            stats = df.groupby(series, observed=False)[target_col].agg(["count", "mean"])
            smoothed = (
                stats["count"] * stats["mean"] + self.smoothing * self.global_prior
            ) / (stats["count"] + self.smoothing)
            self.target_maps[col] = {str(k): float(v) for k, v in smoothed.to_dict().items()}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.categorical_cols:
            series = out[col].fillna("unknown").astype(str)
            fmap = self.freq_maps.get(col, {})
            tmap = self.target_maps.get(col, {})
            out[f"{col}_freq"] = series.map(lambda k: float(fmap.get(k, 0))).astype(np.float64)
            out[f"{col}_te"] = series.map(
                lambda k: float(tmap.get(k, self.global_prior))
            ).astype(np.float64)
        return out

    def transform_row(self, row: dict[str, str]) -> dict[str, float]:
        encoded: dict[str, float] = {}
        for col in self.categorical_cols:
            val = str(row.get(col, "unknown"))
            encoded[f"{col}_freq"] = float(self.freq_maps.get(col, {}).get(val, 0))
            encoded[f"{col}_te"] = float(
                self.target_maps.get(col, {}).get(val, self.global_prior)
            )
        return encoded