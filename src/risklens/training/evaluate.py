from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from risklens.features.pipeline import FeatureArtifacts
from risklens.models.baselines import rule_based_baseline_scores
from risklens.models.calibration import compute_calibration_report
from risklens.models.threshold import compute_portfolio_inr_cost
from risklens.training.train import ChampionModelBundle, predict_bundle_probabilities
from risklens.utils.config import load_yaml, save_yaml
from risklens.utils.io import load_joblib, read_parquet, write_json
from risklens.utils.logging import get_logger

logger = get_logger(__name__)


def recall_at_target_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """Compute true positive rate (recall) at a strict false-positive rate ceiling (e.g. 1% FPR)."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def evaluate_slice_performance(
    df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    t_low: float,
    t_mid: float,
    t_high: float,
    cost_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Slice-based evaluation across amount buckets, time of day, and payment channels."""
    slices: list[tuple[str, pd.Series]] = [
        ("amount_lt_5k", df["amount"] < 5_000),
        ("amount_5k_to_25k", (df["amount"] >= 5_000) & (df["amount"] < 25_000)),
        ("amount_gte_25k", df["amount"] >= 25_000),
        ("night_hours_00_05", df["is_night_tx"] > 0.5),
        ("day_hours_06_23", df["is_night_tx"] <= 0.5),
    ]
    if "channel" in df.columns:
        for ch in df["channel"].astype(str).unique():
            slices.append((f"channel_{ch}", df["channel"].astype(str) == ch))

    results: list[dict[str, Any]] = []
    for name, mask_series in slices:
        mask = mask_series.to_numpy(dtype=bool)
        if mask.sum() < 25 or y_true[mask].sum() < 2:
            continue
        cost_stats = compute_portfolio_inr_cost(
            y_true[mask], probs[mask], amounts[mask], t_low, t_mid, t_high, cost_cfg
        )
        results.append(
            {
                "slice": name,
                "count": int(mask.sum()),
                "fraud_count": int(y_true[mask].sum()),
                "pr_auc": round(float(average_precision_score(y_true[mask], probs[mask])), 5),
                "recall_at_1pct_fpr": round(recall_at_target_fpr(y_true[mask], probs[mask], 0.01), 5),
                "total_cost_inr": cost_stats["total_cost_inr"],
                "avg_cost_per_tx_inr": cost_stats["avg_cost_per_tx_inr"],
            }
        )
    return results


def find_top_costly_misses(
    df: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray, t_mid: float, top_k: int = 20
) -> list[dict[str, Any]]:
    """Identify the 20 highest-rupee-loss false negatives for error analysis."""
    missed_mask = (y_true == 1) & (probs < t_mid)
    missed_df = df.loc[missed_mask, ["transaction_id", "sender_id", "amount", "channel"]].copy()
    missed_df["predicted_prob"] = probs[missed_mask]
    missed_df = missed_df.sort_values("amount", ascending=False).head(top_k)
    return missed_df.to_dict(orient="records")


def run_test_evaluation(
    cost_config_path: str = "configs/cost.yaml",
    drift_config_path: str = "configs/drift.yaml",
) -> dict[str, Any]:
    cost_cfg = load_yaml(cost_config_path)
    test_df = read_parquet("data/processed/test_features.parquet")
    bundle: ChampionModelBundle = load_joblib("models/champion_bundle.joblib")
    feature_artifacts: FeatureArtifacts = load_joblib("models/feature_artifacts.joblib")

    X_test = test_df[bundle.feature_columns]
    y_test = test_df["is_fraud"].to_numpy(dtype=np.int64)
    amounts = test_df["amount"].to_numpy(dtype=np.float64)
    t_low, t_mid, t_high = (
        bundle.thresholds.t_low,
        bundle.thresholds.t_mid,
        bundle.thresholds.t_high,
    )

    preds = predict_bundle_probabilities(bundle, test_df, feature_artifacts)
    cal_prob = preds["calibrated_prob"]
    rule_prob = rule_based_baseline_scores(test_df)

    # Compare Rupee cost of Champion vs Hand-Written Rule Baseline
    champion_cost = compute_portfolio_inr_cost(
        y_test, cal_prob, amounts, t_low, t_mid, t_high, cost_cfg
    )
    rule_cost = compute_portfolio_inr_cost(
        y_test, rule_prob, amounts, 0.12, 0.35, 0.70, cost_cfg
    )
    rupee_savings = round(rule_cost["total_cost_inr"] - champion_cost["total_cost_inr"], 2)

    cal_report = compute_calibration_report(y_test, preds["raw_ensemble_prob"], cal_prob)
    slice_results = evaluate_slice_performance(
        test_df, y_test, cal_prob, amounts, t_low, t_mid, t_high, cost_cfg
    )
    top_misses = find_top_costly_misses(test_df, y_test, cal_prob, t_mid, top_k=20)

    test_pr_auc = round(float(average_precision_score(y_test, cal_prob)), 5)
    report = {
        "model_version": bundle.model_version,
        "test_rows": len(test_df),
        "test_fraud_rate": round(float(y_test.mean()), 5),
        "champion_metrics": {
            "pr_auc": test_pr_auc,
            "roc_auc": round(float(roc_auc_score(y_test, cal_prob)), 5),
            "recall_at_1pct_fpr": round(recall_at_target_fpr(y_test, cal_prob, 0.01), 5),
            "brier_score": cal_report["brier_score_calibrated"],
            "ece": cal_report["expected_calibration_error"],
            **champion_cost,
        },
        "rule_baseline_metrics": {
            "pr_auc": round(float(average_precision_score(y_test, rule_prob)), 5),
            "recall_at_1pct_fpr": round(recall_at_target_fpr(y_test, rule_prob, 0.01), 5),
            **rule_cost,
        },
        "net_rupee_savings_vs_rules_inr": rupee_savings,
        "calibration": cal_report,
        "slice_performance": slice_results,
        "top_20_costly_misses": top_misses,
    }

    write_json(report, "reports/metrics.json")

    # Sync baseline_test_pr_auc in configs/drift.yaml
    drift_cfg = load_yaml(drift_config_path)
    drift_cfg["performance"]["baseline_test_pr_auc"] = test_pr_auc
    save_yaml(drift_cfg, drift_config_path)

    logger.info(
        f"Test Evaluation Complete | Champion PR-AUC={test_pr_auc:.5f} | "
        f"Recall@1%FPR={report['champion_metrics']['recall_at_1pct_fpr']:.4f} | "
        f"Net INR Savings vs Rules=INR {rupee_savings:,.2f}"
    )
    return report


if __name__ == "__main__":
    run_test_evaluation()