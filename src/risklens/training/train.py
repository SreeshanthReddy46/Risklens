from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from risklens.features.pipeline import FeatureArtifacts
from risklens.models.anomaly import IsolationAnomalyDetector
from risklens.models.autoencoder import AutoencoderAnomalyDetector
from risklens.models.baselines import BaselineModelSuite, rule_based_baseline_scores
from risklens.models.calibration import ProbabilityCalibrator, compute_calibration_report
from risklens.models.ensemble import StackedFraudEnsemble
from risklens.models.gbm import GradientBoostingSuite
from risklens.models.gnn import GraphRiskPropagator
from risklens.models.sequence_model import SequenceFraudModel
from risklens.models.threshold import ThresholdOptimizationResult, optimize_cost_thresholds
from risklens.training.tune import tune_lgbm_hyperparameters
from risklens.utils.config import get_settings, load_yaml, save_yaml
from risklens.utils.io import load_joblib, read_parquet, save_joblib
from risklens.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ChampionModelBundle:
    """Complete serialized multi-layer champion model bundle for serving and evaluation."""

    model_version: str
    trained_at_iso: str
    feature_columns: list[str]
    baselines: BaselineModelSuite
    gbm_suite: GradientBoostingSuite
    iforest: IsolationAnomalyDetector
    autoencoder: AutoencoderAnomalyDetector
    sequence_model: SequenceFraudModel
    graph_model: GraphRiskPropagator
    ensemble: StackedFraudEnsemble
    calibrator: ProbabilityCalibrator
    thresholds: ThresholdOptimizationResult
    val_metrics: dict[str, Any]


def predict_bundle_probabilities(
    bundle: ChampionModelBundle,
    df: pd.DataFrame,
    feature_artifacts: FeatureArtifacts,
    initial_seq_histories: dict[str, list[np.ndarray]] | None = None,
) -> dict[str, np.ndarray]:
    """Run all model layers + stacked ensemble + probability calibration on a dataframe."""
    X = df[bundle.feature_columns]

    lgbm_prob = bundle.gbm_suite.predict_lgbm(X)
    iforest_score = bundle.iforest.score(X)
    ae_score = bundle.autoencoder.score(X)
    graph_prob = bundle.graph_model.predict_proba(df)

    seqs, _ = feature_artifacts.seq_projector.build_sequences(
        df, initial_histories=initial_seq_histories
    )
    seq_prob, _ = bundle.sequence_model.predict_proba_and_embeddings(seqs)

    layer_scores = {
        "lgbm_prob": lgbm_prob,
        "iforest_score": iforest_score,
        "autoencoder_score": ae_score,
        "sequence_prob": seq_prob,
        "graph_prob": graph_prob,
    }
    raw_ensemble_prob = bundle.ensemble.predict_proba(layer_scores)
    calibrated_prob = bundle.calibrator.transform(raw_ensemble_prob)

    return {
        **layer_scores,
        "raw_ensemble_prob": raw_ensemble_prob,
        "calibrated_prob": calibrated_prob,
    }


def train_full_pipeline(
    params_path: str = "params.yaml",
    cost_config_path: str = "configs/cost.yaml",
    serving_config_path: str = "configs/serving.yaml",
    log_to_mlflow: bool = True,
) -> ChampionModelBundle:
    params = load_yaml(params_path)
    settings = get_settings()

    train_df = read_parquet("data/processed/train_features.parquet")
    val_df = read_parquet("data/processed/val_features.parquet")
    feature_artifacts: FeatureArtifacts = load_joblib("models/feature_artifacts.joblib")
    feature_cols = feature_artifacts.feature_columns

    X_train = train_df[feature_cols]
    y_train = train_df["is_fraud"].to_numpy(dtype=np.int64)
    X_val = val_df[feature_cols]
    y_val = val_df["is_fraud"].to_numpy(dtype=np.int64)
    val_amounts = val_df["amount"].to_numpy(dtype=np.float64)

    logger.info(
        f"Training all 8 RiskLens layers | features={len(feature_cols)} | "
        f"train={len(train_df):,} | val={len(val_df):,}"
    )

    # Layer 1: Classical Baselines
    baselines = BaselineModelSuite(random_state=int(params.get("seed", 42))).fit(X_train, y_train)

    # Layer 2: Optuna-Tuned LightGBM + XGBoost/CatBoost comparison
    n_trials = int(params["training"].get("optuna_trials", 15))
    best_lgbm_params = tune_lgbm_hyperparameters(
        X_train, y_train, X_val, y_val, n_trials=n_trials
    )
    gbm_suite = GradientBoostingSuite(
        imbalance_strategy="class_weight", custom_lgbm_params=best_lgbm_params
    )
    gbm_suite.fit_lgbm(X_train, y_train, X_val, y_val)
    gbm_suite.fit_comparison_boosters(X_train, y_train, X_val, y_val)

    # Layer 3: Unsupervised Isolation Forest + PyTorch Autoencoder
    iforest = IsolationAnomalyDetector().fit(X_train, y_train)
    autoencoder = AutoencoderAnomalyDetector().fit(X_train, y_train)

    # Layer 4: PyTorch Sequence Transformer
    train_seqs, train_histories = feature_artifacts.seq_projector.build_sequences(train_df)
    val_seqs, _ = feature_artifacts.seq_projector.build_sequences(
        val_df, initial_histories=train_histories
    )
    sequence_model = SequenceFraudModel().fit(train_seqs, y_train)

    # Layer 5: Structural Graph & Mule-Ring Risk Propagator
    graph_model = GraphRiskPropagator().fit(train_df, y_train)

    # Generate validation layer predictions for Layer 6 Stacking + Layer 7 Calibration
    val_layer_scores = {
        "lgbm_prob": gbm_suite.predict_lgbm(X_val),
        "iforest_score": iforest.score(X_val),
        "autoencoder_score": autoencoder.score(X_val),
        "sequence_prob": sequence_model.predict_proba_and_embeddings(val_seqs)[0],
        "graph_prob": graph_model.predict_proba(val_df),
    }

    # Layer 6: Stacked Meta-Learner
    ensemble = StackedFraudEnsemble().fit(val_layer_scores, y_val)
    val_raw_ens = ensemble.predict_proba(val_layer_scores)

    # Layer 7: Probability Calibration
    cal_method = str(params["training"].get("calibration_method", "isotonic"))
    calibrator = ProbabilityCalibrator(method=cal_method).fit(val_raw_ens, y_val)
    val_cal_probs = calibrator.transform(val_raw_ens)
    cal_report = compute_calibration_report(y_val, val_raw_ens, val_cal_probs)

    # Layer 8: Rupee Cost-Based Threshold Optimizer
    thresholds = optimize_cost_thresholds(
        y_true=y_val,
        probs=val_cal_probs,
        amounts=val_amounts,
        cost_config_path=cost_config_path,
    )

    val_metrics = {
        "val_pr_auc_rule_baseline": round(
            float(average_precision_score(y_val, rule_based_baseline_scores(val_df))), 5
        ),
        "val_pr_auc_lr": round(float(average_precision_score(y_val, baselines.predict_lr(X_val))), 5),
        "val_pr_auc_rf": round(float(average_precision_score(y_val, baselines.predict_rf(X_val))), 5),
        "val_pr_auc_lgbm": round(
            float(average_precision_score(y_val, val_layer_scores["lgbm_prob"])), 5
        ),
        "val_pr_auc_xgb": round(
            float(average_precision_score(y_val, gbm_suite.predict_xgb(X_val))), 5
        ),
        "val_pr_auc_catboost": round(
            float(average_precision_score(y_val, gbm_suite.predict_catboost(X_val))), 5
        ),
        "val_pr_auc_sequence": round(
            float(average_precision_score(y_val, val_layer_scores["sequence_prob"])), 5
        ),
        "val_pr_auc_graph": round(
            float(average_precision_score(y_val, val_layer_scores["graph_prob"])), 5
        ),
        "val_pr_auc_ensemble_calibrated": round(
            float(average_precision_score(y_val, val_cal_probs)), 5
        ),
        "val_roc_auc_ensemble": round(float(roc_auc_score(y_val, val_cal_probs)), 5),
        "val_total_cost_inr": thresholds.total_cost_inr,
        "brier_score_calibrated": cal_report["brier_score_calibrated"],
    }

    version_tag = f"v1.0.0-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}"
    run_id = "local-run"

    if log_to_mlflow:
        try:
            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            mlflow.set_experiment(settings.mlflow_experiment_name)
            with mlflow.start_run(run_name=f"champion-{version_tag}") as run:
                run_id = run.info.run_id
                mlflow.log_params(
                    {
                        "n_features": len(feature_cols),
                        "calibration_method": cal_method,
                        "t_low": thresholds.t_low,
                        "t_mid": thresholds.t_mid,
                        "t_high": thresholds.t_high,
                        **{f"lgbm_{k}": v for k, v in best_lgbm_params.items()},
                    }
                )
                mlflow.log_metrics(
                    {k: float(v) for k, v in val_metrics.items() if isinstance(v, (int, float))}
                )
        except Exception as exc:
            logger.warning(f"MLflow server unreachable; continuing with local artifact save: {exc}")

    bundle = ChampionModelBundle(
        model_version=version_tag,
        trained_at_iso=datetime.now(timezone.utc).isoformat(),
        feature_columns=feature_cols,
        baselines=baselines,
        gbm_suite=gbm_suite,
        iforest=iforest,
        autoencoder=autoencoder,
        sequence_model=sequence_model,
        graph_model=graph_model,
        ensemble=ensemble,
        calibrator=calibrator,
        thresholds=thresholds,
        val_metrics=val_metrics,
    )
    save_joblib(bundle, "models/champion_bundle.joblib")

    # Sync serving.yaml with newly calibrated thresholds & champion version
    serving_cfg = load_yaml(serving_config_path)
    serving_cfg["model_version"] = version_tag
    serving_cfg["champion_run_id"] = run_id
    serving_cfg["thresholds"] = {
        "t_low": thresholds.t_low,
        "t_mid": thresholds.t_mid,
        "t_high": thresholds.t_high,
    }
    save_yaml(serving_cfg, serving_config_path)

    logger.info(
        f"Champion bundle saved ({version_tag}) | Val PR-AUC={val_metrics['val_pr_auc_ensemble_calibrated']:.5f} | "
        f"Thresholds=({thresholds.t_low}, {thresholds.t_mid}, {thresholds.t_high}) | "
        f"Val Cost=INR {thresholds.total_cost_inr:,.2f}"
    )
    return bundle


if __name__ == "__main__":
    train_full_pipeline()