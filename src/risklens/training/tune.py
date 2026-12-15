from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score

from risklens.utils.config import load_yaml
from risklens.utils.logging import get_logger

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_lgbm_hyperparameters(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = 20,
    config_path: str = "configs/models/lgbm.yaml",
) -> dict[str, Any]:
    """
    Tune LightGBM hyperparameters maximizing validation PR-AUC (Average Precision)
    using chronological train/validation splits (never random CV).
    """
    cfg = load_yaml(config_path)
    space = cfg["optuna_search_space"]

    X_tr = X_train.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_va = X_val.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    scale_pos = min(25.0, float((y_train == 0).sum() / max(1, int(y_train.sum()))))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "average_precision",
            "boosting_type": "gbdt",
            "n_estimators": int(cfg.get("n_estimators", 600)),
            "learning_rate": trial.suggest_float(
                "learning_rate", space["learning_rate"][0], space["learning_rate"][1], log=True
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves", int(space["num_leaves"][0]), int(space["num_leaves"][1])
            ),
            "max_depth": trial.suggest_int(
                "max_depth", int(space["max_depth"][0]), int(space["max_depth"][1])
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples",
                int(space["min_child_samples"][0]),
                int(space["min_child_samples"][1]),
            ),
            "subsample": trial.suggest_float(
                "subsample", space["subsample"][0], space["subsample"][1]
            ),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", space["colsample_bytree"][0], space["colsample_bytree"][1]
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", space["reg_alpha"][0], space["reg_alpha"][1], log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", space["reg_lambda"][0], space["reg_lambda"][1], log=True
            ),
            "scale_pos_weight": scale_pos,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr,
            y_train,
            eval_set=[(X_va, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        preds = model.predict_proba(X_va)[:, 1]
        return float(average_precision_score(y_val, preds))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=max(1, n_trials))
    logger.info(
        f"Optuna tuning finished ({n_trials} trials) | best_val_pr_auc={study.best_value:.5f}"
    )
    return dict(study.best_params)