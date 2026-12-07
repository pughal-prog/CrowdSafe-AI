"""Turn head-point annotations into ground-truth density maps."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def density_from_points(points: np.ndarray, shape: tuple[int, int], adaptive: bool = True,
                        fixed_sigma: float = 4.0, beta: float = 0.3, k: int = 3) -> np.ndarray:
    """Place a unit Gaussian on every head. Sum of the map equals the number of heads.

    adaptive=True uses the geometry-adaptive kernel from MCNN (Zhang et al., CVPR 2016):
    sigma = beta * mean distance to the k nearest heads. Good for dense, perspective scenes
    such as ShanghaiTech Part A. Use adaptive=False (fixed sigma) for sparse scenes (Part B).
    """
    h, w = shape
    dens = np.zeros((h, w), dtype=np.float32)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)]
    if len(pts) == 0:
        return dens
    if not adaptive or len(pts) <= k:
        for x, y in pts:
            dens[int(y), int(x)] += 1.0
        return gaussian_filter(dens, fixed_sigma, mode="constant")
    dists, _ = cKDTree(pts).query(pts, k=k + 1)
    for (x, y), d in zip(pts, dists):
        sigma = max(1.0, beta * float(np.mean(d[1:])))
        one = np.zeros((h, w), dtype=np.float32)
        one[int(y), int(x)] = 1.0
        r = int(3 * sigma) + 1
        y0, y1, x0, x1 = max(0, int(y) - r), min(h, int(y) + r + 1), max(0, int(x) - r), min(w, int(x) + r + 1)
        patch = gaussian_filter(one[y0:y1, x0:x1], sigma, mode="constant")
        if patch.sum() > 0:
            dens[y0:y1, x0:x1] += patch / patch.sum()
    return dens


def downsample_density(dens: np.ndarray, factor: int = 8) -> np.ndarray:
    """Resize a density map to the network output size while keeping its total count."""
    h, w = dens.shape
    oh, ow = max(1, h // factor), max(1, w // factor)
    total = dens.sum()
    small = cv2.resize(dens, (ow, oh), interpolation=cv2.INTER_AREA)
    if small.sum() > 0:
        small *= total / small.sum()
    return small.astype(np.float32)
