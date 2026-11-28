"""Compact 1D CNN: z-scored beat window -> conv blocks -> pooled embedding (+ standardized side features) -> 5 logits.

With use_waveform=False the conv branch is omitted and the network is a small MLP over the side features
(used for the RR-only comparison).
"""
import torch
from torch import nn


class BeatCNN(nn.Module):
    def __init__(self, n_side, n_classes, channels, kernel_sizes, dropout, hidden, use_side_features, pooled_length=8,
                 use_waveform=True, in_channels=1):
        super().__init__()
        self.use_waveform = use_waveform
        self.use_side_features = use_side_features
        head_in = 0
        if use_waveform:
            layers, c_in = [], in_channels
            for c, k in zip(channels, kernel_sizes):
                layers += [nn.Conv1d(c_in, c, k, padding=k // 2, bias=False), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(2)]
                c_in = c
            self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(pooled_length))
            head_in = c_in * pooled_length
        if use_side_features:
            head_in += n_side
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(head_in, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, beat, side):
        parts = []
        if self.use_waveform:
            parts.append(self.features(beat if beat.dim() == 3 else beat.unsqueeze(1)).flatten(1))
        if self.use_side_features:
            parts.append(side)
        return self.head(torch.cat(parts, dim=1))


class MultiScaleBlock(nn.Module):
    """Parallel kernels (3, 7, 15) -> 1x1 mix -> BN, residual add, ReLU, max-pool(2)."""

    def __init__(self, width):
        super().__init__()
        half = width // 2
        self.branches = nn.ModuleList([nn.Conv1d(width, half, k, padding=k // 2, bias=False) for k in (3, 7, 15)])
        self.mix = nn.Conv1d(3 * half, width, 1, bias=False)
        self.bn = nn.BatchNorm1d(width)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        y = self.bn(self.mix(torch.cat([b(x) for b in self.branches], dim=1)))
        return self.pool(torch.relu(x + y))


class ResMSCNN(nn.Module):
    """Residual multi-scale 1D CNN with the same head/side-feature interface as BeatCNN."""

    def __init__(self, n_side, n_classes, in_channels=1, width=32, blocks=3, dropout=0.3, hidden=64, pooled_length=8):
        super().__init__()
        self.spec = {'type': 'resms', 'in_channels': in_channels, 'width': width, 'blocks': blocks, 'dropout': dropout,
                     'hidden': hidden, 'pooled_length': pooled_length, 'n_side': n_side, 'n_classes': n_classes}
        self.stem = nn.Sequential(nn.Conv1d(in_channels, width, 7, padding=3, bias=False), nn.BatchNorm1d(width), nn.ReLU())
        self.blocks = nn.Sequential(*[MultiScaleBlock(width) for _ in range(blocks)])
        self.pool = nn.AdaptiveAvgPool1d(pooled_length)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width * pooled_length + n_side, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, beat, side):
        x = beat if beat.dim() == 3 else beat.unsqueeze(1)
        return self.head(torch.cat([self.pool(self.blocks(self.stem(x))).flatten(1), side], dim=1))


def build(card):
    arch = card['architecture']
    return BeatCNN(n_side=len(card['side_feature_names']), n_classes=len(card['classes']),
                   channels=arch['channels'], kernel_sizes=arch['kernel_sizes'], dropout=arch['dropout'],
                   hidden=arch['hidden'], use_side_features=arch['use_side_features'],
                   pooled_length=arch.get('pooled_length', 8), use_waveform=arch.get('use_waveform', True),
                   in_channels=arch.get('in_channels', 1))


def pick_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)
