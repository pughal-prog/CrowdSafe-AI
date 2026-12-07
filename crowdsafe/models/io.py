"""Saving and loading model checkpoints."""
from __future__ import annotations

import logging
from pathlib import Path

import torch

from .csrnet import CSRNet
from .forecaster import CrowdForecaster
from .level_classifier import CrowdLevelClassifier

log = logging.getLogger(__name__)


def save_checkpoint(path, model, meta: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, path)


def _load(path, device):
    path = Path(path)
    if not path.exists():
        return None
    return torch.load(path, map_location=device, weights_only=False)


def load_density(path, device) -> tuple[CSRNet, dict]:
    m = CSRNet().to(device).eval()
    ck = _load(path, device)
    if ck is None:
        log.warning("No density weights at %s: using an UNTRAINED model. Run scripts/train_density.py first.", path)
        return m, {"trained": False}
    m.load_state_dict(ck["state_dict"])
    return m, {**ck.get("meta", {}), "trained": True}


def load_classifier(path, device) -> tuple[CrowdLevelClassifier | None, dict]:
    ck = _load(path, device)
    if ck is None:
        log.warning("No classifier weights at %s: crowd level will come from density thresholds only.", path)
        return None, {}
    m = CrowdLevelClassifier().to(device).eval()
    m.load_state_dict(ck["state_dict"])
    return m, ck.get("meta", {})


def load_forecaster(path, device) -> tuple[CrowdForecaster | None, dict]:
    ck = _load(path, device)
    if ck is None:
        log.warning("No forecaster weights at %s: falling back to linear trend forecasts.", path)
        return None, {}
    meta = ck.get("meta", {})
    m = CrowdForecaster(history=meta.get("history", 20), horizon=meta.get("horizon", 10),
                        scale=meta.get("scale", 5.0)).to(device).eval()
    m.load_state_dict(ck["state_dict"])
    return m, meta
