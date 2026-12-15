from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from risklens.utils.config import load_yaml


class TransactionTransformerNet(nn.Module):
    """
    Layer 4 PyTorch Causal-Style Sequence Encoder over an entity's last K transactions.
    Captures sudden behavioral shifts (e.g., dormant account takeover or velocity escalation).
    """

    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.15,
        embed_out_dim: int = 8,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.embed_head = nn.Sequential(
            nn.Linear(d_model, embed_out_dim),
            nn.Tanh(),
        )
        self.classifier = nn.Linear(embed_out_dim, 1)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # seq shape: (B, L, D)
        h = self.input_proj(seq) + self.pos_emb[:, : seq.size(1), :]
        h = self.transformer(h)
        # Pool across sequence emphasizing final position
        pooled = 0.6 * h[:, -1, :] + 0.4 * h.mean(dim=1)
        emb = self.embed_head(pooled)
        logit = self.classifier(emb).squeeze(-1)
        return logit, emb


class SequenceFraudModel:
    """Wrapper around TransactionTransformerNet providing probability scores and embeddings."""

    def __init__(self, config_path: str = "configs/models/sequence.yaml") -> None:
        self.cfg = load_yaml(config_path)
        self.net: TransactionTransformerNet | None = None
        req_dev = str(self.cfg.get("device", "auto"))
        if req_dev == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(req_dev)

    def fit(self, sequences: np.ndarray, y: np.ndarray) -> SequenceFraudModel:
        torch.manual_seed(42)
        _, seq_len, input_dim = sequences.shape
        self.net = TransactionTransformerNet(
            input_dim=input_dim,
            seq_len=seq_len,
            d_model=int(self.cfg.get("d_model", 32)),
            nhead=int(self.cfg.get("nhead", 4)),
            num_layers=int(self.cfg.get("num_layers", 2)),
            dim_feedforward=int(self.cfg.get("dim_feedforward", 64)),
            dropout=float(self.cfg.get("dropout", 0.15)),
            embed_out_dim=int(self.cfg.get("embed_out_dim", 8)),
        ).to(self.device)

        pos_weight_val = min(20.0, float((y == 0).sum() / max(1, int(y.sum()))))
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=self.device)
        )
        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=float(self.cfg.get("learning_rate", 1e-3)),
            weight_decay=float(self.cfg.get("weight_decay", 1e-4)),
        )

        dataset = TensorDataset(
            torch.from_numpy(sequences.astype(np.float32)),
            torch.from_numpy(y.astype(np.float32)),
        )
        loader = DataLoader(
            dataset, batch_size=int(self.cfg.get("batch_size", 256)), shuffle=True
        )

        self.net.train()
        epochs = int(self.cfg.get("epochs", 8))
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                logits, _ = self.net(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba_and_embeddings(
        self, sequences: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.net is None:
            raise RuntimeError("SequenceFraudModel has not been fitted.")
        self.net.eval()
        probs_list: list[np.ndarray] = []
        embs_list: list[np.ndarray] = []
        arr = sequences.astype(np.float32)

        with torch.no_grad():
            for start in range(0, len(arr), 2048):
                chunk = torch.from_numpy(arr[start : start + 2048]).to(self.device)
                logits, emb = self.net(chunk)
                probs_list.append(torch.sigmoid(logits).cpu().numpy())
                embs_list.append(emb.cpu().numpy())

        probs = np.concatenate(probs_list, axis=0)
        embs = np.concatenate(embs_list, axis=0)
        return probs, embs