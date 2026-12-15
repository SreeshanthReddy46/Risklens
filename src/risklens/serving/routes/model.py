from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request

from risklens.models.threshold import compute_portfolio_inr_cost
from risklens.serving.schemas import ThresholdSimulationRequest, ThresholdSimulationResponse
from risklens.utils.config import load_yaml, resolve_path
from risklens.utils.io import read_parquet

router = APIRouter(prefix="/v1", tags=["model"])


@router.get("/model/info")
async def get_model_info(request: Request) -> dict[str, Any]:
    service = request.app.state.scoring_service
    cfg = service.serving_cfg
    bundle = service.bundle
    return {
        "model_version": bundle.model_version if bundle else cfg.get("model_version", "fallback"),
        "champion_run_id": cfg.get("champion_run_id", "local"),
        "trained_at_iso": bundle.trained_at_iso if bundle else None,
        "thresholds": cfg.get("thresholds", {}),
        "fallback_active": service.model_fallback_active,
        "val_metrics": bundle.val_metrics if bundle else {},
    }


@router.post("/simulate/threshold", response_model=ThresholdSimulationResponse)
async def simulate_thresholds(
    payload: ThresholdSimulationRequest, request: Request
) -> ThresholdSimulationResponse:
    if not (payload.t_low < payload.t_mid < payload.t_high):
        raise HTTPException(
            status_code=422,
            detail="Thresholds must strictly satisfy t_low < t_mid < t_high.",
        )

    cost_cfg = load_yaml("configs/cost.yaml")
    val_path = resolve_path("data/processed/val_features.parquet")
    service = request.app.state.scoring_service

    if val_path.exists() and service.bundle is not None:
        val_df = read_parquet(val_path).head(15_000)
        y_true = val_df["is_fraud"].to_numpy(dtype=np.int64)
        amounts = val_df["amount"].to_numpy(dtype=np.float64)
        X_val = val_df[service.bundle.feature_columns]
        probs = service.bundle.calibrator.transform(
            service.bundle.gbm_suite.predict_lgbm(X_val)
        )
    else:
        # Synthetic deterministic calibration sample if offline parquet is not mounted
        rng = np.random.default_rng(42)
        n = 5_000
        y_true = (rng.uniform(0, 1, size=n) < 0.035).astype(np.int64)
        probs = np.where(
            y_true == 1,
            rng.beta(3.2, 2.2, size=n),
            rng.beta(0.6, 14.0, size=n),
        )
        amounts = rng.lognormal(mean=7.5, sigma=1.1, size=n)

    stats = compute_portfolio_inr_cost(
        y_true=y_true,
        probs=probs,
        amounts=amounts,
        t_low=payload.t_low,
        t_mid=payload.t_mid,
        t_high=payload.t_high,
        cost_cfg=cost_cfg,
    )

    return ThresholdSimulationResponse(
        t_low=payload.t_low,
        t_mid=payload.t_mid,
        t_high=payload.t_high,
        sample_size=len(y_true),
        **stats,
    )