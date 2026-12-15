from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from risklens.utils.config import load_yaml


class TabularAutoencoderNet(nn.Module):
    """Symmetric bottleneck MLP autoencoder for unsupervised transaction reconstruction."""

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.1) -> None:
        super().__init__()
        enc_layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)])
            prev = h
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: list[nn.Module] = []
        rev_dims = list(reversed(hidden_dims[:-1])) + [input_dim]
        for idx, h in enumerate(rev_dims):
            dec_layers.append(nn.Linear(prev, h))
            if idx < len(rev_dims) - 1:
                dec_layers.extend([nn.LayerNorm(h), nn.SiLU()])
            prev = h
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


class AutoencoderAnomalyDetector:
    """
    Layer 3b PyTorch Autoencoder trained exclusively on non-fraud transactions.
    Elevated reconstruction error indicates novel fraud rings or unseen behavioral patterns.
    """

    def __init__(self, config_path: str = "configs/models/anomaly.yaml") -> None:
        self.cfg = load_yaml(config_path)["autoencoder"]
        self.scaler = StandardScaler()
        self.net: TabularAutoencoderNet | None = None
        self.p5_err: float = 0.0
        self.p99_err: float = 1.0
        req_dev = str(self.cfg.get("device", "auto"))
        if req_dev == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(req_dev)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> AutoencoderAnomalyDetector:
        torch.manual_seed(42)
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        normal_X = X_clean[y == 0] if (y == 0).sum() > 50 else X_clean
        scaled = self.scaler.fit_transform(normal_X).astype(np.float32)

        input_dim = scaled.shape[1]
        self.net = TabularAutoencoderNet(
            input_dim=input_dim,
            hidden_dims=list(self.cfg.get("hidden_dims", [32, 16, 8])),
            dropout=float(self.cfg.get("dropout", 0.1)),
        ).to(self.device)

        dataset = TensorDataset(torch.from_numpy(scaled))
        loader = DataLoader(
            dataset, batch_size=int(self.cfg.get("batch_size", 256)), shuffle=True
        )
        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=float(self.cfg.get("learning_rate", 1e-3)),
            weight_decay=float(self.cfg.get("weight_decay", 1e-4)),
        )
        criterion = nn.HuberLoss(delta=1.5)

        self.net.train()
        epochs = int(self.cfg.get("epochs", 12))
        for _ in range(epochs):
            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                optimizer.zero_grad()
                recon = self.net(batch_x)
                loss = criterion(recon, batch_x)
                loss.backward()
                optimizer.step()

        raw_err = self._raw_mse(X_clean)
        self.p5_err = float(np.percentile(raw_err, 5))
        self.p99_err = float(np.percentile(raw_err, 99.5))
        return self

    def _raw_mse(self, X_clean: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Autoencoder has not been fitted.")
        scaled = self.scaler.transform(X_clean).astype(np.float32)
        self.net.eval()
        errs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(scaled), 2048):
                chunk = torch.from_numpy(scaled[start : start + 2048]).to(self.device)
                recon = self.net(chunk)
                mse = torch.mean((recon - chunk) ** 2, dim=1).cpu().numpy()
                errs.append(mse)
        return np.concatenate(errs, axis=0) if errs else np.zeros(0, dtype=np.float32)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        raw_err = self._raw_mse(X_clean)
        denom = max(self.p99_err - self.p5_err, 1e-6)
        return np.clip((raw_err - self.p5_err) / denom, 0.0, 1.0)