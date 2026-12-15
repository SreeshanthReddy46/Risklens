from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from risklens.features.pipeline import FeatureArtifacts
from risklens.training.train import ChampionModelBundle, predict_bundle_probabilities
from risklens.utils.config import load_yaml, resolve_path
from risklens.utils.io import load_joblib, read_parquet


def evaluate_delayed_label_performance(drift_config_path: str = "configs/drift.yaml") -> dict[str, Any]:
    """
    Simulate realistic chargeback label arrival delay (only transactions older than
    `label_maturity_days` have confirmed ground-truth labels) and compare matured PR-AUC
    against the champion baseline.
    """
    cfg = load_yaml(drift_config_path)["performance"]
    baseline_pr_auc = float(cfg["baseline_test_pr_auc"])
    drop_limit = float(cfg["pr_auc_relative_drop_alert"])
    maturity_days = float(cfg["label_maturity_days"])

    test_path = resolve_path("data/processed/test_features.parquet")
    bundle_path = resolve_path("models/champion_bundle.joblib")
    art_path = resolve_path("models/feature_artifacts.joblib")

    if not (test_path.exists() and bundle_path.exists() and art_path.exists()):
        return {
            "matured_samples": 0,
            "matured_pr_auc": baseline_pr_auc,
            "baseline_pr_auc": baseline_pr_auc,
            "relative_drop": 0.0,
            "alert_triggered": False,
            "alert_reason": "",
        }

    test_df = read_parquet(test_path)
    max_ts = float(test_df["timestamp"].max())
    maturity_cutoff = max_ts - (maturity_days * 86_400.0)
    matured = test_df[test_df["timestamp"] <= maturity_cutoff].reset_index(drop=True)
    if len(matured) < int(cfg.get("min_labelled_samples", 100)):
        matured = test_df

    bundle: ChampionModelBundle = load_joblib(bundle_path)
    artifacts: FeatureArtifacts = load_joblib(art_path)
    probs = predict_bundle_probabilities(bundle, matured, artifacts)["calibrated_prob"]
    y_true = matured["is_fraud"].to_numpy(dtype=np.int64)

    current_pr_auc = round(float(average_precision_score(y_true, probs)), 5)
    rel_drop = max(0.0, (baseline_pr_auc - current_pr_auc) / max(baseline_pr_auc, 1e-6))
    alert_triggered = rel_drop > drop_limit

    return {
        "matured_samples": int(len(matured)),
        "label_maturity_days": maturity_days,
        "matured_pr_auc": current_pr_auc,
        "baseline_pr_auc": baseline_pr_auc,
        "relative_drop": round(rel_drop, 5),
        "alert_triggered": alert_triggered,
        "alert_reason": (
            f"Delayed-label PR-AUC dropped {rel_drop:.1%} ({current_pr_auc:.4f} vs {baseline_pr_auc:.4f})"
            if alert_triggered
            else ""
        ),
    }