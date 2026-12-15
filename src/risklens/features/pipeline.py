from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from risklens.features.aggregates import (
    add_entity_aggregate_features,
    compute_aggregates_from_history,
)
from risklens.features.base import add_base_and_time_features, compute_base_and_time_row
from risklens.features.encoders import SafeCategoricalEncoder
from risklens.features.graph import TransactionGraphBuilder
from risklens.features.online_store import RedisFeatureStore
from risklens.features.sequence import SEQUENCE_STEP_FEATURES, DeterministicSequenceProjector
from risklens.features.velocity import add_velocity_features, compute_velocity_from_history
from risklens.utils.config import load_yaml
from risklens.utils.io import load_joblib, read_parquet, save_joblib, write_parquet
from risklens.utils.logging import get_logger

logger = get_logger(__name__)

NON_FEATURE_COLS = frozenset(
    {
        "transaction_id",
        "timestamp",
        "sender_id",
        "receiver_id",
        "device_id",
        "transaction_type",
        "source_dataset",
        "is_fraud",
        "product_cd",
        "card_type",
        "card_category",
        "device_type",
        "email_domain_p",
        "email_domain_r",
        "channel",
    }
)


@dataclass
class FeatureArtifacts:
    """Serialized fitted feature transformers reused identically in online serving."""

    encoder: SafeCategoricalEncoder
    graph_builder: TransactionGraphBuilder
    seq_projector: DeterministicSequenceProjector
    feature_columns: list[str]


class FeaturePipeline:
    """
    Unified point-in-time feature pipeline guaranteeing zero training-serving skew.
    """

    def __init__(
        self,
        features_config_path: str = "configs/features.yaml",
        params_path: str = "params.yaml",
        artifacts: FeatureArtifacts | None = None,
    ) -> None:
        self.cfg = load_yaml(features_config_path)
        self.params = load_yaml(params_path)
        self.artifacts = artifacts

    def _compute_batch_frame(
        self,
        df: pd.DataFrame,
        fit: bool,
        reset_graph_state: bool = True,
        initial_seq_histories: dict[str, list[np.ndarray]] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, list[np.ndarray]]]:
        ordered = df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
            drop=True
        )
        feat = add_base_and_time_features(ordered)
        feat = add_velocity_features(feat)
        feat = add_entity_aggregate_features(feat)

        if fit:
            cat_cols = list(self.cfg["categorical_columns"])
            encoder = SafeCategoricalEncoder(categorical_cols=cat_cols).fit(feat)
            graph_builder = TransactionGraphBuilder().fit_snapshot(feat)
            seq_len = int(self.params["features"]["sequence_length"])
            embed_dim = int(self.params["features"]["sequence_embed_dim"])
            seq_projector = DeterministicSequenceProjector(
                seq_len=seq_len,
                embed_dim=embed_dim,
                seed=int(self.params.get("seed", 42)),
            )
        else:
            if self.artifacts is None:
                raise RuntimeError("FeaturePipeline artifacts must be loaded before transform.")
            encoder = self.artifacts.encoder
            graph_builder = self.artifacts.graph_builder
            seq_projector = self.artifacts.seq_projector

        feat = encoder.transform(feat)
        feat = graph_builder.transform_point_in_time(feat, reset_dynamic_state=reset_graph_state)

        if fit:
            seq_projector.fit(feat)

        seqs, updated_histories = seq_projector.build_sequences(
            feat, initial_histories=initial_seq_histories
        )
        embeddings = seq_projector.embed_sequences(seqs)
        for k in range(seq_projector.embed_dim):
            feat[f"seq_emb_{k}"] = embeddings[:, k].astype(np.float64)

        if fit:
            feature_cols = [c for c in feat.columns if c not in NON_FEATURE_COLS]
            self.artifacts = FeatureArtifacts(
                encoder=encoder,
                graph_builder=graph_builder,
                seq_projector=seq_projector,
                feature_columns=feature_cols,
            )

        return feat, updated_histories

    def fit_transform_splits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Fit transformers strictly on `train_df`, then propagate chronological entity
        history sequentially through `val_df` and `test_df` without leakage.
        """
        train_feat, histories = self._compute_batch_frame(
            train_df, fit=True, reset_graph_state=True, initial_seq_histories=None
        )
        val_feat, histories = self._compute_batch_frame(
            val_df, fit=False, reset_graph_state=False, initial_seq_histories=histories
        )
        test_feat, _ = self._compute_batch_frame(
            test_df, fit=False, reset_graph_state=False, initial_seq_histories=histories
        )
        return train_feat, val_feat, test_feat

    def transform_online(
        self,
        tx: dict[str, Any],
        store: RedisFeatureStore | None = None,
        update_store: bool = True,
    ) -> tuple[dict[str, float], bool]:
        """
        Real-time feature builder executing the exact same mathematical definitions
        as `fit_transform_splits` on a single incoming transaction.
        """
        if self.artifacts is None:
            raise RuntimeError("FeatureArtifacts must be initialized for online inference.")

        sender_id = str(tx["sender_id"])
        receiver_id = str(tx["receiver_id"])
        device_id = str(tx["device_id"])
        ts = float(tx["timestamp"])
        amount = max(float(tx["amount"]), 1e-6)

        if store is not None:
            state, degraded = store.get_entity_state(sender_id, receiver_id, device_id)
        else:
            state = {
                "events": [],
                "devices": [],
                "receivers": [],
                "first_seen_ts": None,
                "last_tx_ts": None,
                "seq_steps": [],
                "graph_counts": None,
            }
            degraded = False

        past_events = [(float(e[0]), float(e[1])) for e in state.get("events", []) if float(e[0]) < ts]
        past_amounts = [amt for _, amt in past_events]
        first_seen_ts = state.get("first_seen_ts")
        if first_seen_ts is not None and float(first_seen_ts) >= ts:
            first_seen_ts = min((t for t, _ in past_events), default=None)
        last_tx_ts = max((t for t, _ in past_events), default=None)

        row_dict: dict[str, Any] = {}
        row_dict.update(compute_base_and_time_row(tx, last_tx_ts=last_tx_ts, first_seen_ts=first_seen_ts))
        row_dict.update(compute_velocity_from_history(current_ts=ts, past_events=past_events))
        row_dict.update(
            compute_aggregates_from_history(
                current_amount=amount,
                past_amounts=past_amounts,
                past_devices=set(state.get("devices", [])),
                past_receivers=set(state.get("receivers", [])),
            )
        )
        row_dict.update(self.artifacts.encoder.transform_row(row_dict))
        row_dict.update(
            self.artifacts.graph_builder.query_online(
                sender_id=sender_id,
                receiver_id=receiver_id,
                device_id=device_id,
                redis_graph_counts=state.get("graph_counts"),
            )
        )
        row_dict.update(
            self.artifacts.seq_projector.embed_single_history(state.get("seq_steps", []))
        )

        # Build step vector for this event to append to Redis sequence buffer AFTER feature read
        current_step_vec = [float(row_dict.get(col, 0.0)) for col in SEQUENCE_STEP_FEATURES]
        if store is not None and update_store and not degraded:
            store.update_entity_state(
                sender_id=sender_id,
                receiver_id=receiver_id,
                device_id=device_id,
                timestamp=ts,
                amount=amount,
                seq_step_vector=current_step_vec,
                prior_state=state,
            )

        numeric_features = {
            col: float(row_dict.get(col, 0.0)) for col in self.artifacts.feature_columns
        }
        return numeric_features, degraded


def run_feature_pipeline(
    data_config_path: str = "configs/data.yaml",
    features_config_path: str = "configs/features.yaml",
    params_path: str = "params.yaml",
) -> FeatureArtifacts:
    data_cfg = load_yaml(data_config_path)
    train_df = read_parquet(data_cfg["unified_schema"]["train_path"])
    val_df = read_parquet(data_cfg["unified_schema"]["val_path"])
    test_df = read_parquet(data_cfg["unified_schema"]["test_path"])

    pipeline = FeaturePipeline(
        features_config_path=features_config_path,
        params_path=params_path,
    )
    train_feat, val_feat, test_feat = pipeline.fit_transform_splits(train_df, val_df, test_df)

    write_parquet(train_feat, "data/processed/train_features.parquet")
    write_parquet(val_feat, "data/processed/val_features.parquet")
    write_parquet(test_feat, "data/processed/test_features.parquet")

    assert pipeline.artifacts is not None
    save_joblib(pipeline.artifacts, "models/feature_artifacts.joblib")
    logger.info(
        f"Feature pipeline completed: {len(pipeline.artifacts.feature_columns)} features | "
        f"train={len(train_feat):,}, val={len(val_feat):,}, test={len(test_feat):,}"
    )
    return pipeline.artifacts


def load_feature_pipeline(
    artifacts_path: str = "models/feature_artifacts.joblib",
    features_config_path: str = "configs/features.yaml",
    params_path: str = "params.yaml",
) -> FeaturePipeline:
    artifacts = load_joblib(artifacts_path)
    return FeaturePipeline(
        features_config_path=features_config_path,
        params_path=params_path,
        artifacts=artifacts,
    )


if __name__ == "__main__":
    run_feature_pipeline()