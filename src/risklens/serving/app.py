from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from risklens.serving.middleware import ObservabilityMiddleware
from risklens.serving.predictor import RiskLensScoringService
from risklens.serving.routes import cases, health, model, score


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not hasattr(app.state, "scoring_service"):
        app.state.scoring_service = RiskLensScoringService()
    yield


def create_app(scoring_service: RiskLensScoringService | None = None) -> FastAPI:
    app = FastAPI(
        title="RiskLens Fraud Decisioning API",
        version="1.0.0",
        description="Real-time UPI fraud detection, cost-based decisioning, SHAP & LLM explainability.",
        lifespan=lifespan,
    )
    if scoring_service is not None:
        app.state.scoring_service = scoring_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(ObservabilityMiddleware)

    app.include_router(score.router)
    app.include_router(cases.router)
    app.include_router(model.router)
    app.include_router(health.router)
    return app


app = create_app()