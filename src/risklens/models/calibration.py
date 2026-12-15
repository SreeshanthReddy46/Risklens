from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


@dataclass
class ProbabilityCalibrator:
    """
    Layer 7 Probability Calibration (Isotonic Regression or Platt Sigmoid Scaling).
    Ensures predicted probabilities reflect true empirical fraud incidence so expected
    INR cost optimization is mathematically valid.
    """

    method: str = "isotonic"
    iso: IsotonicRegression | None = field(init=False, default=None)
    platt: LogisticRegression | None = field(init=False, default=None)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> ProbabilityCalibrator:
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            self.iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
            self.iso.fit(p, y_true)
        elif self.method == "platt":
            self.platt = LogisticRegression(C=1.0, max_iter=300)
            self.platt.fit(logit(p).reshape(-1, 1), y_true)
        else:
            raise ValueError(f"Unsupported calibration method: {self.method}")
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic" and self.iso is not None:
            return np.clip(self.iso.transform(p), 1e-5, 1.0 - 1e-5)
        if self.method == "platt" and self.platt is not None:
            return np.clip(self.platt.predict_proba(logit(p).reshape(-1, 1))[:, 1], 1e-5, 1.0 - 1e-5)
        return p


def compute_calibration_report(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    calibrated_probs: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Compute Brier score, Expected Calibration Error (ECE), and reliability curve bins."""
    brier_before = float(brier_score_loss(y_true, np.clip(raw_probs, 0.0, 1.0)))
    brier_after = float(brier_score_loss(y_true, np.clip(calibrated_probs, 0.0, 1.0)))

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve_bins = []
    n = len(y_true)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (calibrated_probs >= lo) & (
            calibrated_probs <= hi if i == n_bins - 1 else calibrated_probs < hi
        )
        count = int(mask.sum())
        if count > 0:
            mean_pred = float(calibrated_probs[mask].mean())
            frac_pos = float(y_true[mask].mean())
            ece += (count / max(1, n)) * abs(mean_pred - frac_pos)
            curve_bins.append(
                {
                    "bin_low": round(float(lo), 2),
                    "bin_high": round(float(hi), 2),
                    "count": count,
                    "mean_predicted_prob": round(mean_pred, 5),
                    "empirical_fraud_rate": round(frac_pos, 5),
                }
            )

    return {
        "brier_score_uncalibrated": round(brier_before, 6),
        "brier_score_calibrated": round(brier_after, 6),
        "expected_calibration_error": round(float(ece), 6),
        "reliability_bins": curve_bins,
    }