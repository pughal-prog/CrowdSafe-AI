"""Crowd level classifier following the base paper (Alotaibi et al., IEEE Access 2025).

The paper extracts features with an SE-DenseNet and classifies crowd density with an
attention bidirectional GRU (ABiGRU). Here a short clip of T frames goes through a compact
SE-DenseNet, each frame becomes a feature vector, and the ABiGRU reads the sequence and
outputs one of four levels: low, moderate, high, critical.

The paper tunes hyperparameters with the Osprey Optimization Algorithm; this project uses
standard training (see scripts/train_classifier.py) and leaves hyperparameter search as
future work.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: re-weights channels using global context."""

    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(ch, max(ch // r, 4)), nn.ReLU(inplace=True),
                                nn.Linear(max(ch // r, 4), ch), nn.Sigmoid())

    def forward(self, x):
        w = self.fc(x.mean(dim=(2, 3)))
        return x * w[:, :, None, None]


class DenseLayer(nn.Module):
    def __init__(self, in_ch: int, growth: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(in_ch), nn.ReLU(inplace=True), nn.Conv2d(in_ch, 4 * growth, 1, bias=False),
            nn.BatchNorm2d(4 * growth), nn.ReLU(inplace=True), nn.Conv2d(4 * growth, growth, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return torch.cat([x, self.block(x)], dim=1)


class SEDenseBlock(nn.Module):
    def __init__(self, in_ch: int, n_layers: int, growth: int):
        super().__init__()
        layers, ch = [], in_ch
        for _ in range(n_layers):
            layers.append(DenseLayer(ch, growth))
            ch += growth
        self.layers = nn.Sequential(*layers)
        self.se = SEBlock(ch)
        self.out_ch = ch

    def forward(self, x):
        return self.se(self.layers(x))


class Transition(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(nn.BatchNorm2d(in_ch), nn.ReLU(inplace=True),
                                   nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.AvgPool2d(2))

    def forward(self, x):
        return self.block(x)


class SEDenseNet(nn.Module):
    """Compact DenseNet with an SE block after each dense block."""

    def __init__(self, growth: int = 16, blocks=(4, 6, 8), init_ch: int = 32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, init_ch, 7, stride=2, padding=3, bias=False),
                                  nn.BatchNorm2d(init_ch), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        mods, ch = [], init_ch
        for i, n in enumerate(blocks):
            blk = SEDenseBlock(ch, n, growth)
            mods.append(blk)
            ch = blk.out_ch
            if i < len(blocks) - 1:
                mods.append(Transition(ch, ch // 2))
                ch //= 2
        self.features = nn.Sequential(*mods, nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.out_dim = ch

    def forward(self, x):
        return F.adaptive_avg_pool2d(self.features(self.stem(x)), 1).flatten(1)


class AttentionBiGRU(nn.Module):
    """Bidirectional GRU with additive attention pooling over time."""

    def __init__(self, in_dim: int, hidden: int = 128, n_classes: int = 4):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, n_classes))

    def forward(self, seq):  # seq: B x T x D
        h, _ = self.gru(seq)
        a = torch.softmax(self.att(h), dim=1)  # B x T x 1
        ctx = (a * h).sum(dim=1)
        return self.head(ctx), a.squeeze(-1)


class CrowdLevelClassifier(nn.Module):
    def __init__(self, n_classes: int = 4):
        super().__init__()
        self.backbone = SEDenseNet()
        self.temporal = AttentionBiGRU(self.backbone.out_dim, n_classes=n_classes)

    def forward(self, clip):  # clip: B x T x 3 x H x W
        b, t = clip.shape[:2]
        feats = self.backbone(clip.flatten(0, 1)).view(b, t, -1)
        logits, attn = self.temporal(feats)
        return logits, attn
