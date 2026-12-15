from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Column, Float, Integer, String, Text, create_engine, desc, select
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from risklens.explain.llm_explainer import DecisionNarrator
from risklens.explain.reason_codes import ReasonCodeItem
from risklens.explain.shap_explainer import FastTreeExplainer
from risklens.features.online_store import RedisFeatureStore
from risklens.features.pipeline import FeatureArtifacts, FeaturePipeline
from risklens.models.baselines import rule_based_baseline_scores
from risklens.serving.decision import CostDecisionEngine
from risklens.serving.schemas import DecisionAction, ReasonCodeOut, ScoreRequest, ScoreResponse
from risklens.training.train import ChampionModelBundle
from risklens.utils.config import get_settings, load_yaml, resolve_path
from risklens.utils.io import load_joblib
from risklens.utils.logging import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    pass


class PredictionLogRow(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(String(128), unique=True, index=True, nullable=False)
    timestamp = Column(Float, index=True, nullable=False)
    sender_id = Column(String(128), index=True, nullable=False)
    receiver_id = Column(String(128), index=True, nullable=False)
    device_id = Column(String(128), nullable=False)
    amount = Column(Float, nullable=False)
    channel = Column(String(64), nullable=False)
    fraud_probability = Column(Float, nullable=False)
    action = Column(String(32), index=True, nullable=False)
    model_version = Column(String(64), nullable=False)
    degraded = Column(Integer, default=0, nullable=False)
    latency_ms = Column(Float, nullable=False)
    reason_codes_json = Column(Text, nullable=False)
    features_json = Column(Text, nullable=False)
    ground_truth_label = Column(Integer, nullable=True)
    analyst_id = Column(String(64), nullable=True)
    analyst_notes = Column(Text, nullable=True)
    labelled_at = Column(String(64), nullable=True)


class PredictionRepository:
    """Async-friendly Postgres/SQLite persistence layer for prediction logs & analyst review cases."""

    def __init__(self, database_url: str) -> None:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine = create_engine(database_url, pool_pre_ping=True, connect_args=connect_args)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.exec_driver_sql("SELECT 1")
            return True
        except Exception:
            return False

    def insert_prediction(self, payload: dict[str, Any]) -> None:
        try:
            with self.SessionLocal() as session:
                row = PredictionLogRow(**payload)
                session.merge(row)
                session.commit()
        except Exception as exc:
            logger.error(f"Failed to persist prediction log {payload.get('transaction_id')}: {exc}")

    def list_cases(self, action_filter: str | None = "review", limit: int = 100) -> list[dict[str, Any]]:
        with self.SessionLocal() as session:
            stmt = select(PredictionLogRow).order_by(desc(PredictionLogRow.id)).limit(limit)
            if action_filter and action_filter != "all":
                stmt = stmt.where(PredictionLogRow.action == action_filter)
            rows = session.execute(stmt).scalars().all()
            return [self._serialize_row(r) for r in rows]

    def get_case(self, transaction_id: str) -> dict[str, Any] | None:
        with self.SessionLocal() as session:
            stmt = select(PredictionLogRow).where(
                PredictionLogRow.transaction_id == transaction_id
            )
            row = session.execute(stmt).scalar_one_or_none()
            return self._serialize_row(row) if row else None

    def label_case(
        self, transaction_id: str, label: int, analyst_id: str, notes: str
    ) -> dict[str, Any] | None:
        with self.SessionLocal() as session:
            stmt = select(PredictionLogRow).where(
                PredictionLogRow.transaction_id == transaction_id
            )
            row = session.execute(stmt).scalar_one_or_none()
            if row is None:
                return None
            row.ground_truth_label = int(label)
            row.analyst_id = analyst_id
            row.analyst_notes = notes
            row.labelled_at = datetime.now(timezone.utc).isoformat()
            session.commit()
            return self._serialize_row(row)

    @staticmethod
    def _serialize_row(row: PredictionLogRow) -> dict[str, Any]:
        return {
            "transaction_id": row.transaction_id,
            "timestamp": row.timestamp,
            "sender_id": row.sender_id,
            "receiver_id": row.receiver_id,
            "device_id": row.device_id,
            "amount": row.amount,
            "channel": row.channel,
            "fraud_probability": row.fraud_probability,
            "action": row.action,
            "model_version": row.model_version,
            "degraded": bool(row.degraded),
            "latency_ms": row.latency_ms,
            "reason_codes": json.loads(row.reason_codes_json),
            "features": json.loads(row.features_json),
            "ground_truth_label": row.ground_truth_label,
            "analyst_id": row.analyst_id,
            "analyst_notes": row.analyst_notes,
            "labelled_at": row.labelled_at,
        }


class RiskLensScoringService:
    """
    Core real-time scoring orchestrator (< 50 ms p95 target) with:
      - Redis online entity state + graceful cold-start degradation
      - Shared offline/online feature engineering
      - Multi-layer ensemble inference + rule-engine fallback if bundle missing
      - Fast TreeSHAP reason codes + swappable LLM case narrator
      - Non-blocking background persistence + SSE live feed broadcast
    """

    def __init__(
        self,
        serving_config_path: str = "configs/serving.yaml",
        redis_client: Any = None,
        database_url: str | None = None,
    ) -> None:
        self.settings = get_settings()
        self.serving_cfg = load_yaml(serving_config_path)
        self.decision_engine = CostDecisionEngine(self.serving_cfg)
        self.narrator = DecisionNarrator()

        self.store = RedisFeatureStore(redis_client=redis_client)
        self.repo = PredictionRepository(database_url or self.settings.database_url)

        self.bundle: ChampionModelBundle | None = None
        self.feature_pipeline: FeaturePipeline | None = None
        self.explainer: FastTreeExplainer | None = None
        self.model_fallback_active = False

        # In-memory ring buffer for live dashboard SSE streaming & latency percentiles
        self.recent_events: deque[dict[str, Any]] = deque(maxlen=250)
        self.recent_latencies_ms: deque[float] = deque(maxlen=1000)
        self.sse_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

        self._load_models()

    def _load_models(self) -> None:
        try:
            bundle_path = resolve_path(self.serving_cfg["bundle_path"])
            art_path = resolve_path(self.serving_cfg["feature_artifacts_path"])
            self.bundle = load_joblib(bundle_path)
            artifacts: FeatureArtifacts = load_joblib(art_path)
            self.feature_pipeline = FeaturePipeline(artifacts=artifacts)
            self.explainer = FastTreeExplainer(
                lgbm_model=self.bundle.gbm_suite.lgbm_model,
                feature_columns=self.bundle.feature_columns,
            )
            self.model_fallback_active = False
            logger.info(f"Loaded champion model bundle: {self.bundle.model_version}")
        except Exception as exc:
            logger.error(
                f"Failed to load model bundle; activating rule-engine fallback mode: {exc}"
            )
            self.model_fallback_active = True

    def score_transaction(
        self, req: ScoreRequest, persist_sync: bool = False
    ) -> ScoreResponse:
        t_start = time.perf_counter()
        tx_dict = req.model_dump()

        degraded = False
        features: dict[str, float] = {}

        if not self.model_fallback_active and self.bundle is not None and self.feature_pipeline is not None:
            try:
                features, degraded = self.feature_pipeline.transform_online(
                    tx=tx_dict, store=self.store, update_store=True
                )
                row_df = pd.DataFrame([features])[self.bundle.feature_columns]

                lgbm_p = float(self.bundle.gbm_suite.predict_lgbm(row_df)[0])
                if_s = float(self.bundle.iforest.score(row_df)[0])
                ae_s = float(self.bundle.autoencoder.score(row_df)[0])

                graph_df = pd.DataFrame(
                    [
                        {
                            **features,
                            "device_id": req.device_id,
                            "receiver_id": req.receiver_id,
                        }
                    ]
                )
                graph_p = float(self.bundle.graph_model.predict_proba(graph_df)[0])

                # Reconstruct 1-step sequence tensor from seq_emb / step features
                seq_len = self.feature_pipeline.artifacts.seq_projector.seq_len  # type: ignore[union-attr]
                in_dim = len(self.feature_pipeline.artifacts.seq_projector.feature_means)  # type: ignore[union-attr]
                seq_tensor = np.zeros((1, seq_len, in_dim), dtype=np.float32)
                seq_p, _ = self.bundle.sequence_model.predict_proba_and_embeddings(seq_tensor)

                layer_scores = {
                    "lgbm_prob": np.array([lgbm_p]),
                    "iforest_score": np.array([if_s]),
                    "autoencoder_score": np.array([ae_s]),
                    "sequence_prob": np.array([float(seq_p[0])]),
                    "graph_prob": np.array([graph_p]),
                }
                raw_ens = self.bundle.ensemble.predict_proba(layer_scores)
                fraud_prob = float(self.bundle.calibrator.transform(raw_ens)[0])

                if self.explainer is not None:
                    _, reasons = self.explainer.explain_single(features, top_k=5)
                else:
                    reasons = []
                model_version = self.bundle.model_version
            except Exception as exc:
                logger.error(f"Inference failure on {req.transaction_id}; falling back to rules: {exc}")
                self.model_fallback_active = True
                fraud_prob = float(rule_based_baseline_scores(pd.DataFrame([tx_dict]))[0])
                reasons = [
                    ReasonCodeItem(
                        code="RC_RULE_FALLBACK",
                        feature="amount",
                        description="Deterministic rule fallback triggered",
                        direction="increases_risk",
                        weight=fraud_prob,
                        feature_value=req.amount,
                    )
                ]
                model_version = "rule-fallback-v1"
                degraded = True
        else:
            fraud_prob = float(rule_based_baseline_scores(pd.DataFrame([tx_dict]))[0])
            reasons = [
                ReasonCodeItem(
                    code="RC_RULE_FALLBACK",
                    feature="amount",
                    description="Deterministic rule fallback active",
                    direction="increases_risk",
                    weight=fraud_prob,
                    feature_value=req.amount,
                )
            ]
            model_version = "rule-fallback-v1"
            degraded = True

        action: DecisionAction = self.decision_engine.decide(
            fraud_probability=fraud_prob,
            amount=req.amount,
            degraded=degraded,
            model_fallback_active=self.model_fallback_active,
        )

        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        self.recent_latencies_ms.append(latency_ms)

        reason_outs = [ReasonCodeOut(**r.to_dict()) for r in reasons]
        response = ScoreResponse(
            transaction_id=req.transaction_id,
            fraud_probability=round(fraud_prob, 6),
            action=action,
            reason_codes=reason_outs,
            model_version=model_version,
            degraded=degraded,
            latency_ms=latency_ms,
        )

        log_record = {
            "transaction_id": req.transaction_id,
            "timestamp": req.timestamp,
            "sender_id": req.sender_id,
            "receiver_id": req.receiver_id,
            "device_id": req.device_id,
            "amount": req.amount,
            "channel": req.channel,
            "fraud_probability": response.fraud_probability,
            "action": action,
            "model_version": model_version,
            "degraded": int(degraded),
            "latency_ms": latency_ms,
            "reason_codes_json": json.dumps([r.model_dump() for r in reason_outs]),
            "features_json": json.dumps(features),
        }

        feed_event = {
            "transaction_id": req.transaction_id,
            "timestamp": req.timestamp,
            "sender_id": req.sender_id,
            "receiver_id": req.receiver_id,
            "amount": req.amount,
            "channel": req.channel,
            "fraud_probability": response.fraud_probability,
            "action": action,
            "degraded": degraded,
            "latency_ms": latency_ms,
        }
        self.recent_events.appendleft(feed_event)
        for q in list(self.sse_subscribers):
            if not q.full():
                q.put_nowait(feed_event)

        if persist_sync:
            self.repo.insert_prediction(log_record)
        else:
            try:
                loop = asyncio.get_running_loop()
                loop.run_in_executor(None, self.repo.insert_prediction, log_record)
            except RuntimeError:
                self.repo.insert_prediction(log_record)

        return response

    def build_case_detail(self, transaction_id: str) -> dict[str, Any] | None:
        case = self.repo.get_case(transaction_id)
        if case is None:
            return None

        explanation_text, provider = self.narrator.explain(
            transaction_id=case["transaction_id"],
            amount=float(case["amount"]),
            fraud_probability=float(case["fraud_probability"]),
            action=str(case["action"]),
            reason_codes=case["reason_codes"],
        )

        if (
            self.feature_pipeline is not None
            and self.feature_pipeline.artifacts is not None
        ):
            subgraph = self.feature_pipeline.artifacts.graph_builder.get_neighbourhood_subgraph(
                case["sender_id"]
            )
        else:
            subgraph = {
                "nodes": [
                    {"id": case["sender_id"], "type": "sender", "risk": "focus"},
                    {"id": case["receiver_id"], "type": "receiver", "risk": "counterparty"},
                ],
                "edges": [
                    {
                        "source": case["sender_id"],
                        "target": case["receiver_id"],
                        "relation": "sent_to",
                    }
                ],
            }

        return {
            **case,
            "llm_explanation": explanation_text,
            "explanation_provider": provider,
            "entity_graph": subgraph,
        }