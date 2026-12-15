from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from scipy.special import expit
from xgboost import XGBClassifier

from risklens.utils.config import load_yaml


def _focal_loss_objective(y_true: np.ndarray, y_pred_logits: np.ndarray, gamma: float = 2.0):
    """Custom numerically stable Focal Loss gradient and hessian for LightGBM."""
    p = expit(y_pred_logits)
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    y = y_true.astype(np.float64)

    # pt = p if y=1 else 1-p
    pt = np.where(y == 1.0, p, 1.0 - p)
    mod = (1.0 - pt) ** gamma
    grad_bce = p - y
    grad = mod * (gamma * pt * np.log(pt) * (1.0 - 2.0 * y) / (1.0 - pt + 1e-7) + grad_bce)
    hess = np.maximum(mod * p * (1.0 - p), 1e-6)
    return grad, hess


@dataclass
class GradientBoostingSuite:
    """
    Layer 2 Supervised Tabular Models: LightGBM (primary), XGBoost, and CatBoost.
    Supports imbalance handling strategies: 'none', 'class_weight', 'smote', 'focal_loss'.
    """

    config_path: str = "configs/models/lgbm.yaml"
    imbalance_strategy: str = "class_weight"
    custom_lgbm_params: dict[str, Any] = field(default_factory=dict)
    lgbm_model: Any = field(init=False, default=None)
    xgb_model: XGBClassifier | None = field(init=False, default=None)
    cat_model: CatBoostClassifier | None = field(init=False, default=None)
    uses_focal_logits: bool = field(init=False, default=False)

    def _prepare_training_data(
        self, X: pd.DataFrame, y: np.ndarray
    ) -> tuple[pd.DataFrame, np.ndarray, float]:
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        pos_count = max(1, int(y.sum()))
        neg_count = max(1, int((y == 0).sum()))
        scale_pos = float(neg_count / pos_count)

        if self.imbalance_strategy == "smote" and pos_count >= 6:
            smote = SMOTE(sampling_strategy=0.20, random_state=42, k_neighbors=min(5, pos_count - 1))
            X_res, y_res = smote.fit_resample(X_clean, y)
            return pd.DataFrame(X_res, columns=X.columns), y_res, 1.0

        if self.imbalance_strategy == "class_weight":
            return X_clean, y, min(scale_pos, 25.0)

        return X_clean, y, 1.0

    def fit_lgbm(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> GradientBoostingSuite:
        cfg = load_yaml(self.config_path)
        params = {
            k: v
            for k, v in cfg.items()
            if k != "optuna_search_space"
        }
        params.update(self.custom_lgbm_params)

        X_tr, y_tr, scale_pos = self._prepare_training_data(X_train, y_train)
        if self.imbalance_strategy == "class_weight":
            params["scale_pos_weight"] = scale_pos

        if self.imbalance_strategy == "focal_loss":
            params.pop("objective", None)
            params["objective"] = _focal_loss_objective
            self.uses_focal_logits = True
        else:
            self.uses_focal_logits = False

        clf = lgb.LGBMClassifier(**params)
        if X_val is not None and y_val is not None:
            X_va = X_val.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            clf.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
        else:
            clf.fit(X_tr, y_tr)

        self.lgbm_model = clf
        return self

    def fit_comparison_boosters(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> GradientBoostingSuite:
        """Train XGBoost and CatBoost counterparts on the same features for Layer 2 comparison."""
        X_tr = X_train.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_va = X_val.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        pos_weight = min(25.0, float((y_train == 0).sum() / max(1, int(y_train.sum()))))

        self.xgb_model = XGBClassifier(
            n_estimators=450,
            learning_rate=0.04,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            early_stopping_rounds=35,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
        self.xgb_model.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)

        self.cat_model = CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            scale_pos_weight=pos_weight,
            eval_metric="PRAUC",
            random_seed=42,
            verbose=False,
        )
        self.cat_model.fit(X_tr, y_train, eval_set=(X_va, y_val), early_stopping_rounds=40, verbose=False)
        return self

    def predict_lgbm(self, X: pd.DataFrame) -> np.ndarray:
        if self.lgbm_model is None:
            raise RuntimeError("LightGBM model has not been fitted.")
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if self.uses_focal_logits:
            raw = self.lgbm_model.predict(X_clean, raw_score=True)
            return expit(raw)
        return self.lgbm_model.predict_proba(X_clean)[:, 1]

    def predict_xgb(self, X: pd.DataFrame) -> np.ndarray:
        if self.xgb_model is None:
            raise RuntimeError("XGBoost model has not been fitted.")
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return self.xgb_model.predict_proba(X_clean)[:, 1]

    def predict_catboost(self, X: pd.DataFrame) -> np.ndarray:
        if self.cat_model is None:
            raise RuntimeError("CatBoost model has not been fitted.")
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return self.cat_model.predict_proba(X_clean)[:, 1]