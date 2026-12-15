from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEQUENCE_STEP_FEATURES = [
    "log_amount",
    "hour_of_day",
    "is_night_tx",
    "secs_since_last_tx",
    "tx_count_1h",
    "amount_zscore_entity",
    "shared_device_entity_count",
    "email_domains_match",
]


@dataclass
class DeterministicSequenceProjector:
    """
    Builds fixed-length (seq_len, step_dim) chronological windows of an entity's
    strictly prior K transactions and projects them into dense behavioral embeddings
    (upgraded by the trained PyTorch Transformer/LSTM encoder during model training).
    """

    seq_len: int = 10
    embed_dim: int = 8
    seed: int = 42
    projection_matrix: np.ndarray = field(init=False)
    feature_means: np.ndarray = field(init=False)
    feature_stds: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        in_dim = len(SEQUENCE_STEP_FEATURES)
        # Orthogonal-like scaled projection for stable initial embeddings
        raw_w = rng.normal(0.0, 1.0 / np.sqrt(in_dim), size=(in_dim, self.embed_dim))
        self.projection_matrix = raw_w.astype(np.float32)
        self.feature_means = np.zeros(in_dim, dtype=np.float32)
        self.feature_stds = np.ones(in_dim, dtype=np.float32)

    def fit(self, df: pd.DataFrame) -> DeterministicSequenceProjector:
        mat = df[SEQUENCE_STEP_FEATURES].to_numpy(dtype=np.float32)
        mat = np.nan_to_num(mat, nan=0.0, posinf=10.0, neginf=-10.0)
        self.feature_means = mat.mean(axis=0)
        self.feature_stds = np.maximum(mat.std(axis=0), 1e-4)
        return self

    def build_sequences(
        self, df: pd.DataFrame, initial_histories: dict[str, list[np.ndarray]] | None = None
    ) -> tuple[np.ndarray, dict[str, list[np.ndarray]]]:
        """
        Return tensor of shape (N, seq_len, len(SEQUENCE_STEP_FEATURES)) where index i
        contains ONLY the entity's transactions strictly preceding row i.
        """
        n = len(df)
        f_dim = len(SEQUENCE_STEP_FEATURES)
        seqs = np.zeros((n, self.seq_len, f_dim), dtype=np.float32)

        raw_mat = df[SEQUENCE_STEP_FEATURES].to_numpy(dtype=np.float32)
        raw_mat = np.nan_to_num(raw_mat, nan=0.0, posinf=10.0, neginf=-10.0)
        norm_mat = (raw_mat - self.feature_means) / self.feature_stds

        histories: dict[str, list[np.ndarray]] = defaultdict(list)
        if initial_histories:
            for k, v in initial_histories.items():
                histories[k] = list(v[-self.seq_len :])

        senders = df["sender_id"].astype(str).to_numpy()
        for i in range(n):
            s = senders[i]
            hist = histories[s]
            if hist:
                window = np.asarray(hist[-self.seq_len :], dtype=np.float32)
                seqs[i, -len(window) :, :] = window
            hist.append(norm_mat[i])
            if len(hist) > self.seq_len:
                del hist[0]

        return seqs, dict(histories)

    def embed_sequences(self, seqs: np.ndarray) -> np.ndarray:
        """
        Recency-weighted temporal pooling + projection to (N, embed_dim).
        Replaced/augmented by PyTorch Transformer embeddings when sequence model is trained.
        """
        # Exponential recency weights emphasizing most recent transactions in window
        weights = np.exp(np.linspace(-1.5, 0.0, self.seq_len, dtype=np.float32))
        weights /= weights.sum()
        pooled = np.einsum("nld,l->nd", seqs, weights)
        emb = np.tanh(pooled @ self.projection_matrix)
        return emb

    def embed_single_history(self, past_step_vectors: list[list[float]]) -> dict[str, float]:
        """Online single-entity embedding computation from Redis stored step vectors."""
        seq = np.zeros((1, self.seq_len, len(SEQUENCE_STEP_FEATURES)), dtype=np.float32)
        if past_step_vectors:
            arr = np.asarray(past_step_vectors[-self.seq_len :], dtype=np.float32)
            norm_arr = (arr - self.feature_means) / self.feature_stds
            seq[0, -len(norm_arr) :, :] = norm_arr
        emb = self.embed_sequences(seq)[0]
        return {f"seq_emb_{k}": float(emb[k]) for k in range(self.embed_dim)}