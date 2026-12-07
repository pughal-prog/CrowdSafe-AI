"""Camera zones: polygons in normalised coordinates with a real floor area in m2."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Zone:
    name: str
    polygon: list  # [[x, y], ...] in 0..1
    area_m2: float
    _masks: dict = field(default_factory=dict, repr=False)

    def mask(self, h: int, w: int) -> np.ndarray:
        key = (h, w)
        if key not in self._masks:
            m = np.zeros((h, w), np.uint8)
            pts = np.array([[x * w, y * h] for x, y in self.polygon], np.int32)
            cv2.fillPoly(m, [pts], 1)
            self._masks[key] = m.astype(bool)
        return self._masks[key]

    def pixel_polygon(self, h: int, w: int) -> np.ndarray:
        return np.array([[x * w, y * h] for x, y in self.polygon], np.int32)


def zones_from_config(cfg: dict) -> list[Zone]:
    zs = cfg.get("zones") or [{"name": "Full view", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]], "area_m2": 100}]
    return [Zone(z["name"], z["polygon"], float(z["area_m2"])) for z in zs]


def zone_counts(density: np.ndarray, zones: list[Zone]) -> list[float]:
    """Sum the density map inside each zone. density is the network output (any resolution)."""
    h, w = density.shape
    return [float(density[z.mask(h, w)].sum()) for z in zones]
