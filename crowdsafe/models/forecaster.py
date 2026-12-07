"""LSTM forecaster for crowd build-up (our extension to the base paper).

Input: the last `history` density values of one zone (persons per m2).
Output: the next `horizon` density values.
Values are scaled by `scale` (a typical critical density) so inputs sit roughly in 0..2.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class CrowdForecaster(nn.Module):
    def __init__(self, history: int = 20, horizon: int = 10, hidden: int = 64, layers: int = 2, scale: float = 5.0):
        super().__init__()
        self.history, self.horizon, self.scale = history, horizon, scale
        # features per step: value and first difference
        self.lstm = nn.LSTM(2, hidden, num_layers=layers, batch_first=True, dropout=0.1 if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, horizon))

    def forward(self, x):  # x: B x history (scaled)
        d = torch.diff(x, dim=1, prepend=x[:, :1])
        h, _ = self.lstm(torch.stack([x, d], dim=-1))
        # predict changes relative to the last observed value, which keeps forecasts stable
        return x[:, -1:] + self.head(h[:, -1])

    @torch.no_grad()
    def predict(self, series) -> np.ndarray:
        """series: 1-D sequence of densities (any length). Returns `horizon` future densities."""
        s = np.asarray(series, dtype=np.float32)
        if len(s) == 0:
            return np.zeros(self.horizon, dtype=np.float32)
        if len(s) < self.history:
            s = np.concatenate([np.full(self.history - len(s), s[0], dtype=np.float32), s])
        x = torch.from_numpy(s[-self.history:] / self.scale).unsqueeze(0).to(next(self.parameters()).device)
        y = self(x).squeeze(0).cpu().numpy() * self.scale
        return np.clip(y, 0, None)
