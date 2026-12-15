"""1D CNN used on raw windows and on Morlet time profiles."""

from __future__ import annotations

import torch
from torch import nn

from . import WINDOW


def _conv_block(in_channels, out_channels, kernel_size=8, dropout=None):
    layers = [
        nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=1, bias=False, padding=kernel_size // 2),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
    ]
    if dropout:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class RippleClassifier(nn.Module):
    """Three convolution blocks (32, 64, 512 channels) and a linear layer.

    Same architecture as the original. The flattened feature size, hard-coded
    to 66 in the original (valid only for 512-sample inputs), is now computed
    from ``input_length``.
    """

    def __init__(self, input_length=WINDOW, num_classes=2, dropout=0.35, final_channels=512):
        super().__init__()
        self.conv_block1 = _conv_block(1, 32, dropout=dropout)
        self.conv_block2 = _conv_block(32, 64)
        self.conv_block3 = _conv_block(64, final_channels)
        with torch.no_grad():
            n_features = self._features(torch.zeros(1, 1, input_length)).numel()
        self.logits = nn.Linear(n_features, num_classes)

    def _features(self, x):
        return self.conv_block3(self.conv_block2(self.conv_block1(x)))

    def forward(self, x):
        """``x`` has shape (batch, 1, input_length); returns logits (batch, num_classes)."""
        features = self._features(x)
        return self.logits(features.reshape(features.shape[0], -1))
