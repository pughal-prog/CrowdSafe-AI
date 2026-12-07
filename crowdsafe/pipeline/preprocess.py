"""Frame preprocessing: resize and bilateral filtering (noise removal, as in the base paper)."""
from __future__ import annotations

import cv2
import numpy as np


def preprocess(frame_bgr: np.ndarray, width: int, bilateral: dict | None = None) -> np.ndarray:
    """Return a resized, denoised BGR frame whose sides are multiples of 8 (CSRNet output stride)."""
    h, w = frame_bgr.shape[:2]
    nw = max(8, (width // 8) * 8)
    nh = max(8, int(round(h * nw / w / 8)) * 8)
    out = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    if bilateral:
        out = cv2.bilateralFilter(out, bilateral.get("d", 7), bilateral.get("sigma_color", 50),
                                  bilateral.get("sigma_space", 50))
    return out
