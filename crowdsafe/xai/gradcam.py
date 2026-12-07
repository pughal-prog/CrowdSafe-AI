"""Grad-CAM explanations for the density model.

Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based
Localization", ICCV 2017.

The target is the predicted head count (sum of the density map), optionally restricted to one
zone, so the heatmap shows which image regions push the count up.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.layer = model, layer
        self._act, self._grad = None, None
        layer.register_forward_hook(self._save_act)

    def _save_act(self, _m, _i, out):
        self._act = out
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self._grad = grad

    def __call__(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> np.ndarray:
        """x: 1x3xHxW input. mask: optional HxW (input size) 0/1 zone mask. Returns HxW heatmap in 0..1."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(False)
            density = self.model(x)
            if mask is not None:
                m = F.interpolate(mask[None, None].float(), size=density.shape[-2:], mode="nearest").to(density.device)
                target = (density * m).sum()
            else:
                target = density.sum()
            target.backward()
        w = self._grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self._act).sum(dim=1)).squeeze(0).detach()
        cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.cpu().numpy()
        return cam / cam.max() if cam.max() > 0 else cam


def overlay(img_bgr: np.ndarray, heat: np.ndarray, alpha: float = 0.45, cmap=cv2.COLORMAP_JET) -> np.ndarray:
    h = cv2.resize(heat, (img_bgr.shape[1], img_bgr.shape[0]))
    color = cv2.applyColorMap(np.uint8(255 * np.clip(h, 0, 1)), cmap)
    return cv2.addWeighted(img_bgr, 1 - alpha, color, alpha, 0)
