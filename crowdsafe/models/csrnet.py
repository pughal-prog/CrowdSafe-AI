"""CSRNet density estimation network.

Li, Zhang and Chen, "CSRNet: Dilated Convolutional Neural Networks for Understanding the
Highly Congested Scenes", CVPR 2018.

Front end: the first 10 conv layers of VGG16 (output stride 8).
Back end: six dilated 3x3 convs, then a 1x1 conv that outputs a one-channel density map.
The sum of the density map is the estimated head count.
"""
from __future__ import annotations

import torch
import torch.nn as nn

FRONTEND_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512]
BACKEND_CFG = [512, 512, 512, 256, 128, 64]


def _make_layers(cfg, in_ch=3, dilation=1):
    layers = []
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(2, 2))
        else:
            # ReLU is not in-place so Grad-CAM hooks can read activations and gradients
            layers += [nn.Conv2d(in_ch, v, 3, padding=dilation, dilation=dilation), nn.ReLU()]
            in_ch = v
    return nn.Sequential(*layers)


class CSRNet(nn.Module):
    def __init__(self, pretrained_frontend: bool = False):
        super().__init__()
        self.frontend = _make_layers(FRONTEND_CFG)
        self.backend = _make_layers(BACKEND_CFG, in_ch=512, dilation=2)
        self.output = nn.Conv2d(64, 1, 1)
        self._init_weights()
        if pretrained_frontend:
            self.load_vgg16_frontend()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def load_vgg16_frontend(self):
        """Copy ImageNet VGG16 weights into the front end (downloads once, needs internet)."""
        from torchvision.models import VGG16_Weights, vgg16

        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        src = [m for m in vgg.features if isinstance(m, nn.Conv2d)]
        dst = [m for m in self.frontend if isinstance(m, nn.Conv2d)]
        for s, d in zip(src, dst):
            d.weight.data.copy_(s.weight.data)
            d.bias.data.copy_(s.bias.data)

    @property
    def last_conv(self) -> nn.Conv2d:
        """Layer used for Grad-CAM."""
        return [m for m in self.backend if isinstance(m, nn.Conv2d)][-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend(x)
        x = self.backend(x)
        return torch.relu(self.output(x))  # density is never negative


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_tensor(img_rgb) -> torch.Tensor:
    """HxWx3 uint8 RGB numpy image -> normalised 1x3xHxW tensor."""
    import numpy as np

    x = torch.from_numpy(np.ascontiguousarray(img_rgb)).float().permute(2, 0, 1) / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)
