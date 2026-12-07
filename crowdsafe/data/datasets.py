"""PyTorch datasets for training the density model and the crowd level classifier.

ShanghaiTech layout expected (as in the Kaggle / original release):
    <root>/part_A/train_data/images/IMG_1.jpg
    <root>/part_A/train_data/ground-truth/GT_IMG_1.mat
    <root>/part_A/test_data/...
    <root>/part_B/...
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset

from ..models.csrnet import IMAGENET_MEAN, IMAGENET_STD
from .density import density_from_points, downsample_density
from .synthetic import sample_image, sample_scene_crop

_MEAN = np.array(IMAGENET_MEAN, np.float32)
_STD = np.array(IMAGENET_STD, np.float32)


def normalise(img_rgb: np.ndarray) -> torch.Tensor:
    x = (img_rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def load_shanghaitech_points(mat_path: Path) -> np.ndarray:
    m = loadmat(str(mat_path))
    return m["image_info"][0, 0][0, 0][0].astype(np.float32)


def shanghaitech_items(root: str | Path, part: str = "A", split: str = "train"):
    d = Path(root) / f"part_{part}" / f"{split}_data"
    if not d.exists():  # some copies use part_A_final etc.
        cands = list(Path(root).glob(f"part_{part}*/{split}_data"))
        if not cands:
            raise FileNotFoundError(f"Could not find part_{part}/{split}_data under {root}")
        d = cands[0]
    items = []
    for img in sorted((d / "images").glob("*.jpg")):
        gt = d / "ground-truth" / f"GT_{img.stem}.mat"
        if gt.exists():
            items.append((img, gt))
    if not items:
        raise FileNotFoundError(f"No image/ground-truth pairs in {d}")
    return items


class ShanghaiTechDensity(Dataset):
    """Images, density maps at 1/8 resolution, and head counts. Density maps are cached as .npy."""

    def __init__(self, root, part="A", split="train", crop=(256, 256), max_side=1024, train=True,
                 bilateral=(7, 50, 50)):
        self.items = shanghaitech_items(root, part, split)
        self.bilateral = bilateral  # same noise removal as the live pipeline, so train and test images match
        self.adaptive = part.upper() == "A"
        self.crop, self.max_side, self.train = crop, max_side, train

    def __len__(self):
        return len(self.items)

    def _load(self, i):
        img_path, gt_path = self.items[i]
        img = cv2.imread(str(img_path))
        if self.bilateral:
            img = cv2.bilateralFilter(img, *self.bilateral)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pts = load_shanghaitech_points(gt_path)
        h, w = img.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        if self.train and min(h, w) * s < min(self.crop):  # small images: upscale so a full crop fits
            s = min(self.crop) / min(h, w)
        if s != 1.0:
            img = cv2.resize(img, (int(w * s), int(h * s)))
            pts = pts * s
        cache = gt_path.with_suffix(f".dens{img.shape[0]}x{img.shape[1]}.npy")
        if cache.exists():
            dens = np.load(cache)
        else:
            dens = density_from_points(pts, img.shape[:2], adaptive=self.adaptive)
            np.save(cache, dens)
        return img, dens

    def __getitem__(self, i):
        img, dens = self._load(i)
        h, w = img.shape[:2]
        if self.train:
            ch, cw = min(self.crop[0], h), min(self.crop[1], w)
            y, x = np.random.randint(0, h - ch + 1), np.random.randint(0, w - cw + 1)
            img, dens = img[y:y + ch, x:x + cw], dens[y:y + ch, x:x + cw]
            if np.random.rand() < 0.5:
                img, dens = img[:, ::-1], dens[:, ::-1]
        h8, w8 = (img.shape[0] // 8) * 8, (img.shape[1] // 8) * 8
        img, dens = img[:h8, :w8], dens[:h8, :w8]
        return normalise(img), torch.from_numpy(downsample_density(np.ascontiguousarray(dens))[None]), float(dens.sum())


class SyntheticDensity(Dataset):
    """scene=True: crops of full 360x640 scenes processed like live video (recommended)."""

    def __init__(self, n=500, h=256, w=320, max_people=400, seed=0, scene=False):
        self.n, self.h, self.w, self.max_people, self.seed, self.scene = n, h, w, max_people, seed, scene

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 100003 + i)
        if self.scene:
            img, pts = sample_scene_crop(self.h, self.w, rng=rng)
        else:
            img, pts = sample_image(self.h, self.w, self.max_people, rng)
        dens = density_from_points(pts, (self.h, self.w), adaptive=False, fixed_sigma=3.0)
        return normalise(img), torch.from_numpy(downsample_density(dens)[None]), float(len(pts))


# ------------------------------------------------------------- crowd level classification data
def count_to_level(count: float, bins=(100, 300, 600)) -> int:
    """Image-level label from the head count: low < bins[0] <= moderate < bins[1] <= high < bins[2] <= critical.
    Choose bins to suit your dataset (ShanghaiTech A counts range from about 30 to 3000)."""
    return int(np.searchsorted(bins, count, side="right"))


class LevelClips(Dataset):
    """Clips of T frames with one crowd level label.

    For still-image datasets (ShanghaiTech) a clip is T random crops/jitters of the same image,
    which imitates a camera watching a scene for a few seconds. For video datasets, replace this
    with T consecutive frames.
    """

    def __init__(self, source: Dataset, counts: list[float], bins=(100, 300, 600), t=4, size=160, train=True):
        self.source, self.counts, self.bins, self.t, self.size, self.train = source, counts, bins, t, size, train

    def __len__(self):
        return len(self.source)

    def __getitem__(self, i):
        x = self.source[i][0]  # 3xHxW normalised
        frames = []
        for _ in range(self.t):
            f = x
            if self.train:
                _, h, w = f.shape
                s = np.random.uniform(0.85, 1.0)
                ch, cw = int(h * s), int(w * s)
                y0, x0 = np.random.randint(0, h - ch + 1), np.random.randint(0, w - cw + 1)
                f = f[:, y0:y0 + ch, x0:x0 + cw]
                f = f + 0.05 * torch.randn_like(f)
            frames.append(torch.nn.functional.interpolate(f[None], size=(self.size, self.size), mode="bilinear",
                                                          align_corners=False)[0])
        return torch.stack(frames), count_to_level(self.counts[i], self.bins)
