"""Synthetic crowd data.

Used to test the whole system without any downloads and to create a demo video. A model
trained only on synthetic images will NOT work on real CCTV footage: train on ShanghaiTech
(scripts/train_density.py --data ...) for real results.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.special import expit

CLOTHES = np.array([[40, 57, 192], [193, 134, 46], [63, 208, 244], [96, 174, 39], [241, 240, 236],
                    [173, 68, 142], [34, 126, 230], [94, 73, 52], [200, 200, 60], [60, 60, 200]], dtype=np.uint8)


def _background(h: int, w: int, rng) -> np.ndarray:
    base = rng.integers(110, 160)
    bg = np.full((h, w, 3), base, np.uint8)
    noise = rng.normal(0, 10, (h // 8 + 1, w // 8 + 1, 3)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    for x in range(0, w, int(rng.integers(60, 120))):  # paving lines
        cv2.line(bg, (x, 0), (x, h), (int(base) - 20,) * 3, 1)
    return bg


def scale_at(y: float, h: int) -> float:
    """Perspective: people near the top (far away) look smaller."""
    return 0.45 + 0.9 * (y / h)


def render(points: np.ndarray, h: int, w: int, rng=None, bg: np.ndarray | None = None) -> np.ndarray:
    """Draw people whose heads are at `points` (x, y). Far people first so near ones overlap them."""
    rng = rng or np.random.default_rng()
    img = bg.copy() if bg is not None else _background(h, w, rng)
    order = np.argsort(points[:, 1]) if len(points) else []
    for i in order:
        x, y = points[i]
        s = scale_at(y, h) * 9
        col = tuple(int(c) for c in CLOTHES[(i * 7) % len(CLOTHES)])
        cv2.ellipse(img, (int(x), int(y + s * 1.1)), (int(s * 1.3), int(s * 1.6)), 0, 0, 360, col, -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), max(2, int(s * 0.75)), (30, 30, 40), -1, cv2.LINE_AA)
    return img


def repel(p: np.ndarray, base_r: float = 13.0, strength: float = 0.6, h: float = 360.0) -> np.ndarray:
    """Push people apart so they keep personal space (radius grows with perspective).
    Keeps every annotated head visible, which matters for honest training labels."""
    if len(p) < 2:
        return p
    diff = p[:, None, :] - p[None, :, :]
    dist = np.maximum(np.linalg.norm(diff, axis=-1), 1e-3) + np.eye(len(p)) * 1e6
    r = base_r * (0.5 + 0.9 * p[:, 1] / h)[:, None]
    push = np.clip((r - dist) / r, 0, None)[..., None] * diff / dist[..., None]
    return p + strength * push.sum(axis=1) * base_r / 4


def random_points(n: int, h: int, w: int, rng, clusters: int = 3, spacing: bool = False) -> np.ndarray:
    if n == 0:
        return np.zeros((0, 2), np.float32)
    centres = np.c_[rng.uniform(0.1, 0.9, clusters) * w, rng.uniform(0.15, 0.9, clusters) * h]
    idx = rng.integers(0, clusters, n)
    spread = rng.uniform(0.06, 0.25, clusters) * min(h, w)
    pts = centres[idx] + rng.normal(0, 1, (n, 2)) * spread[idx, None]
    uniform = rng.random(n) < 0.3
    pts[uniform] = np.c_[rng.uniform(0, w, uniform.sum()), rng.uniform(0, h, uniform.sum())]
    pts[:, 0] = np.clip(pts[:, 0], 2, w - 3)
    pts[:, 1] = np.clip(pts[:, 1], 2, h - 3)
    if spacing:
        for _ in range(4):
            pts = repel(pts, strength=0.8, h=h)
            pts[:, 0] = np.clip(pts[:, 0], 2, w - 3)
            pts[:, 1] = np.clip(pts[:, 1], 2, h - 3)
    return pts.astype(np.float32)


def sample_image(h: int = 256, w: int = 320, max_people: int = 400, rng=None):
    """One synthetic training image. Returns (RGB image, head points)."""
    rng = rng or np.random.default_rng()
    n = int(rng.integers(0, max_people + 1))
    pts = random_points(n, h, w, rng, clusters=int(rng.integers(1, 5)))
    img = render(pts, h, w, rng)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), pts


def sample_scene_crop(h: int = 128, w: int = 160, canvas=(360, 640), max_people: int = 1100, rng=None,
                      bilateral=(7, 50, 50)):
    """A crop from a full-size scene, processed like live video (blur + bilateral filter).
    Scenes include empty areas, walls, signs and lines so the model learns that these are not people."""
    rng = rng or np.random.default_rng()
    H, W = canvas
    n = int(rng.integers(0, max_people + 1)) if rng.random() > 0.1 else 0
    pts = random_points(n, H, W, rng, clusters=int(rng.integers(1, 5)), spacing=True)
    bg = _background(H, W, rng)
    for _ in range(int(rng.integers(0, 4))):  # distractors: boxes, signs, lines
        x0, y0 = int(rng.integers(0, W - 40)), int(rng.integers(0, H - 30))
        col = tuple(int(c) for c in rng.integers(20, 90, 3))
        if rng.random() < 0.5:
            cv2.rectangle(bg, (x0, y0), (x0 + int(rng.integers(30, 120)), y0 + int(rng.integers(20, 90))), col, -1)
            cv2.putText(bg, "GATE", (x0 + 4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        else:
            cv2.line(bg, (x0, 0), (x0, H), (90, 90, 90), 1)
    img = render(pts, H, W, rng, bg=bg)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    if bilateral:
        img = cv2.bilateralFilter(img, *bilateral)
    y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
    crop = img[y:y + h, x:x + w]
    keep = (pts[:, 0] >= x) & (pts[:, 0] < x + w) & (pts[:, 1] >= y) & (pts[:, 1] < y + h) if len(pts) else np.zeros(0, bool)
    pts = pts[keep] - np.array([x, y], np.float32) if len(pts) else pts
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), pts


# ---------------------------------------------------------------- time series for the forecaster
def crowd_series(length: int, rng, peak_density: float | None = None) -> np.ndarray:
    """A plausible density curve (persons/m2): calm, build-up, plateau or surge, dispersal, with noise."""
    t = np.arange(length, dtype=np.float32)
    base = rng.uniform(0.2, 1.5)
    peak = peak_density if peak_density is not None else rng.uniform(1.0, 7.0)
    start = rng.uniform(0.05, 0.6) * length
    rise = rng.uniform(0.05, 0.35) * length
    hold = rng.uniform(0.0, 0.4) * length
    fall = rng.uniform(0.05, 0.4) * length
    up = expit((t - start - rise / 2) / (rise / 8 + 1e-3))
    down = expit(-(t - start - rise - hold - fall / 2) / (fall / 8 + 1e-3))
    s = base + (peak - base) * up * down
    if rng.random() < 0.3:  # sudden surge, e.g. a gate opening or a train arriving
        c = rng.uniform(0.2, 0.9) * length
        s += rng.uniform(0.5, 2.5) * np.exp(-((t - c) / rng.uniform(2, 8)) ** 2)
    s += rng.normal(0, 0.08, length) + np.cumsum(rng.normal(0, 0.01, length))
    return np.clip(s, 0, None).astype(np.float32)
