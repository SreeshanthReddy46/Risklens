from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from risklens.features.pipeline import FeatureArtifacts
from risklens.models.threshold import compute_portfolio_inr_cost
from risklens.monitoring.drift import run_drift_monitoring
from risklens.training.train import (
    ChampionModelBundle,
    predict_bundle_probabilities,
    train_full_pipeline,
)
from risklens.utils.config import load_yaml
from risklens.utils.io import load_joblib, read_parquet, write_json
from risklens.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_challenger_gate(
    champion: ChampionModelBundle,
    challenger: ChampionModelBundle,
    drift_config_path: str = "configs/drift.yaml",
    cost_config_path: str = "configs/cost.yaml",
) -> dict[str, Any]:
    """
    Blueprint Sec 2.5 & Sec 12 Promotion Gate:
    Never auto-deploy blindly. Promote challenger ONLY if it beats champion PR-AUC and
    reduces INR portfolio loss on the latest holdout window.
    """
    gate_cfg = load_yaml(drift_config_path)["promotion_gate"]
    cost_cfg = load_yaml(cost_config_path)
    test_df = read_parquet("data/processed/test_features.parquet")
    artifacts: FeatureArtifacts = load_joblib("models/feature_artifacts.joblib")

    y_test = test_df["is_fraud"].to_numpy(dtype=np.int64)
    amounts = test_df["amount"].to_numpy(dtype=np.float64)

    champ_probs = predict_bundle_probabilities(champion, test_df, artifacts)["calibrated_prob"]
    chall_probs = predict_bundle_probabilities(challenger, test_df, artifacts)["calibrated_prob"]

    champ_pr = float(average_precision_score(y_test, champ_probs))
    chall_pr = float(average_precision_score(y_test, chall_probs))

    champ_cost = compute_portfolio_inr_cost(
        y_test,
        champ_probs,
        amounts,
        champion.thresholds.t_low,
        champion.thresholds.t_mid,
        champion.thresholds.t_high,
        cost_cfg,
    )["total_cost_inr"]

    chall_cost = compute_portfolio_inr_cost(
        y_test,
        chall_probs,
        amounts,
        challenger.thresholds.t_low,
        challenger.thresholds.t_mid,
        challenger.thresholds.t_high,
        cost_cfg,
    )["total_cost_inr"]

    pr_gain = chall_pr - champ_pr
    cost_reduction_pct = (champ_cost - chall_cost) / max(champ_cost, 1.0)

    promoted = (pr_gain >= float(gate_cfg["min_pr_auc_improvement"])) and (
        cost_reduction_pct >= float(gate_cfg["min_cost_reduction_pct"])
    )

    decision = {
        "champion_version": champion.model_version,
        "challenger_version": challenger.model_version,
        "champion_pr_auc": round(champ_pr, 5),
        "challenger_pr_auc": round(chall_pr, 5),
        "champion_cost_inr": champ_cost,
        "challenger_cost_inr": chall_cost,
        "promoted": promoted,
    }
    write_json(decision, "reports/promotion_gate.json")
    logger.info(f"Champion/Challenger Gate Result: {decision}")
    return decision


if __name__ == "__main__":
    drift_res = run_drift_monitoring()
    old_champion: ChampionModelBundle = load_joblib("models/champion_bundle.joblib")
    new_challenger = train_full_pipeline(log_to_mlflow=True)
    evaluate_challenger_gate(old_champion, new_challenger)