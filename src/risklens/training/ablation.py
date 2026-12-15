from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from risklens.features.pipeline import FeatureArtifacts
from risklens.models.baselines import BaselineModelSuite, rule_based_baseline_scores
from risklens.models.gbm import GradientBoostingSuite
from risklens.models.threshold import optimize_cost_thresholds
from risklens.training.evaluate import recall_at_target_fpr
from risklens.training.train import ChampionModelBundle, predict_bundle_probabilities
from risklens.utils.config import load_yaml, resolve_path
from risklens.utils.io import load_joblib, read_parquet, write_json
from risklens.utils.logging import get_logger

logger = get_logger(__name__)


def run_ablation_and_imbalance_study(
    features_config_path: str = "configs/features.yaml",
    cost_config_path: str = "configs/cost.yaml",
) -> dict[str, Any]:
    """
    Execute the progressive feature-group ablation table (Runs 0..8 from Blueprint Sec 11)
    and class-imbalance strategy comparison, writing Markdown + JSON reports.
    """
    feat_cfg = load_yaml(features_config_path)["feature_groups"]
    train_df = read_parquet("data/processed/train_features.parquet")
    val_df = read_parquet("data/processed/val_features.parquet")
    test_df = read_parquet("data/processed/test_features.parquet")
    bundle: ChampionModelBundle = load_joblib("models/champion_bundle.joblib")
    artifacts: FeatureArtifacts = load_joblib("models/feature_artifacts.joblib")

    y_train = train_df["is_fraud"].to_numpy(dtype=np.int64)
    y_val = val_df["is_fraud"].to_numpy(dtype=np.int64)
    y_test = test_df["is_fraud"].to_numpy(dtype=np.int64)
    val_amt = val_df["amount"].to_numpy(dtype=np.float64)
    test_amt = test_df["amount"].to_numpy(dtype=np.float64)

    def _cols_available(groups: list[str]) -> list[str]:
        selected: list[str] = []
        for g in groups:
            for c in feat_cfg.get(g, []):
                if c in train_df.columns and c not in selected:
                    selected.append(c)
        return selected

    base_cols = _cols_available(["base", "time"])
    vel_agg_cols = _cols_available(["base", "time", "velocity", "aggregates"])
    graph_cols = _cols_available(["base", "time", "velocity", "aggregates", "graph"])
    anom_cols = _cols_available(["base", "time", "velocity", "aggregates", "graph", "anomaly"])
    seq_cols = _cols_available(
        ["base", "time", "velocity", "aggregates", "graph", "anomaly", "sequence"]
    )

    ablation_rows: list[dict[str, Any]] = []

    def _record_run(run_id: str, features_label: str, model_label: str, val_p: np.ndarray, test_p: np.ndarray) -> None:
        opt = optimize_cost_thresholds(y_val, val_p, val_amt, cost_config_path)
        from risklens.models.threshold import compute_portfolio_inr_cost

        cost_cfg = load_yaml(cost_config_path)
        test_cost = compute_portfolio_inr_cost(
            y_test, test_p, test_amt, opt.t_low, opt.t_mid, opt.t_high, cost_cfg
        )
        ablation_rows.append(
            {
                "run": run_id,
                "features": features_label,
                "model": model_label,
                "pr_auc": round(float(average_precision_score(y_test, test_p)), 5),
                "recall_at_1pct_fpr": round(recall_at_target_fpr(y_test, test_p, 0.01), 5),
                "rupee_cost_inr": test_cost["total_cost_inr"],
            }
        )

    # Run 0: Hand-written rules
    _record_run(
        "Rule baseline",
        "None",
        "Hand-written rules",
        rule_based_baseline_scores(val_df),
        rule_based_baseline_scores(test_df),
    )

    # Runs 1 & 2: Base + Classical Baselines
    base_suite = BaselineModelSuite().fit(train_df[base_cols], y_train)
    _record_run(
        "1",
        "Base + Time",
        "Logistic Regression",
        base_suite.predict_lr(val_df[base_cols]),
        base_suite.predict_lr(test_df[base_cols]),
    )
    _record_run(
        "2",
        "Base + Time",
        "Random Forest",
        base_suite.predict_rf(val_df[base_cols]),
        base_suite.predict_rf(test_df[base_cols]),
    )

    # Runs 3..7: Incremental LightGBM feature layers
    progressive_stages = [
        ("3", "Base + Time", base_cols),
        ("4", "+ Velocity & Aggregates", vel_agg_cols),
        ("5", "+ Graph Features", graph_cols),
        ("6", "+ Anomaly Scores", anom_cols),
        ("7", "+ Sequence Embeddings", seq_cols),
    ]
    for run_id, label, cols in progressive_stages:
        gbm = GradientBoostingSuite(imbalance_strategy="class_weight")
        gbm.fit_lgbm(train_df[cols], y_train, val_df[cols], y_val)
        _record_run(run_id, label, "LightGBM", gbm.predict_lgbm(val_df[cols]), gbm.predict_lgbm(test_df[cols]))

    # Run 8: Full Champion Stacked + Calibrated
    val_preds = predict_bundle_probabilities(bundle, val_df, artifacts)["calibrated_prob"]
    test_preds = predict_bundle_probabilities(bundle, test_df, artifacts)["calibrated_prob"]
    _record_run("8", "All Layers", "Stacked & Calibrated Champion", val_preds, test_preds)

    # Imbalance handling comparison table on full feature set
    imbalance_rows: list[dict[str, Any]] = []
    for strat in ["none", "class_weight", "smote", "focal_loss", "threshold_only"]:
        eff_strat = "none" if strat == "threshold_only" else strat
        gbm_imb = GradientBoostingSuite(imbalance_strategy=eff_strat)
        gbm_imb.fit_lgbm(train_df[seq_cols], y_train, val_df[seq_cols], y_val)
        vp = gbm_imb.predict_lgbm(val_df[seq_cols])
        tp = gbm_imb.predict_lgbm(test_df[seq_cols])
        opt = optimize_cost_thresholds(y_val, vp, val_amt, cost_config_path)
        from risklens.models.threshold import compute_portfolio_inr_cost

        t_cost = compute_portfolio_inr_cost(
            y_test, tp, test_amt, opt.t_low, opt.t_mid, opt.t_high, load_yaml(cost_config_path)
        )
        imbalance_rows.append(
            {
                "strategy": strat,
                "pr_auc": round(float(average_precision_score(y_test, tp)), 5),
                "recall_at_1pct_fpr": round(recall_at_target_fpr(y_test, tp, 0.01), 5),
                "rupee_cost_inr": t_cost["total_cost_inr"],
            }
        )

    payload = {"ablation_table": ablation_rows, "imbalance_comparison": imbalance_rows}
    write_json(payload, "reports/ablation.json")

    md_lines = [
        "# RiskLens Feature Ablation & Imbalance Benchmark Report",
        "",
        "## Progressive Feature Layer Ablation (Test Set)",
        "",
        "| Run | Features | Model | PR-AUC | Recall @ 1% FPR | Total Cost (INR) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for r in ablation_rows:
        md_lines.append(
            f"| {r['run']} | {r['features']} | {r['model']} | {r['pr_auc']:.5f} | "
            f"{r['recall_at_1pct_fpr']:.4f} | ₹{r['rupee_cost_inr']:,.2f} |"
        )

    md_lines.extend(
        [
            "",
            "## Class Imbalance Strategy Comparison (LightGBM)",
            "",
            "| Strategy | PR-AUC | Recall @ 1% FPR | Total Cost (INR) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for r in imbalance_rows:
        md_lines.append(
            f"| `{r['strategy']}` | {r['pr_auc']:.5f} | {r['recall_at_1pct_fpr']:.4f} | "
            f"₹{r['rupee_cost_inr']:,.2f} |"
        )

    out_md = resolve_path("reports/ablation.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Saved ablation report to reports/ablation.md and reports/ablation.json")
    return payload


if __name__ == "__main__":
    run_ablation_and_imbalance_study()