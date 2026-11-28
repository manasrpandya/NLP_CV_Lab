import numpy as np
import torch
from torch import nn
from torch.nn import functional as f
from torchvision.models import ResNet18_Weights, resnet18

from lmk.data import mean, std

grid_size = 32
n_points = 98


def conv(cin, cout, k=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class HeatmapNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.top = conv(256, 64)
        self.mid = conv(192, 64, 3)
        self.out = nn.Sequential(conv(128, 96, 3), nn.Conv2d(96, n_points, 1))
        self.register_buffer("mean", torch.from_numpy(mean.copy())[None, :, None, None])
        self.register_buffer("std", torch.from_numpy(std.copy())[None, :, None, None])

    def forward(self, x):
        x = (x / 255.0 - self.mean) / self.std
        a = self.stem(x)
        b = self.layer2(a)
        c = self.top(self.layer3(b))
        b = self.mid(torch.cat((b, f.interpolate(c, scale_factor=2, mode="nearest")), dim=1))
        return self.out(torch.cat((a, f.interpolate(b, scale_factor=2, mode="nearest")), dim=1))


def loss(logits, xy, sigma=1.05):
    n = logits.shape[-1]
    axis = torch.arange(n, device=logits.device)
    ctr = xy * n - 0.5
    dx = (axis - ctr[..., 0, None]).square().unsqueeze(-2)
    dy = (axis - ctr[..., 1, None]).square().unsqueeze(-1)
    target = (-(dx + dy).flatten(2) / (2 * sigma**2)).softmax(-1)
    valid = ((xy >= 0) & (xy <= 1)).all(dim=-1)
    ce = -(target * logits.float().flatten(2).log_softmax(-1)).sum(-1)
    return (ce * valid).sum() / valid.sum().clamp(min=1)


def decode(logits):
    *shape, h, w = logits.shape
    a = logits.reshape(-1, h * w)
    idx = a.argmax(axis=-1)
    row = np.arange(len(a))
    x, y = idx % w, idx // w
    center = a[row, idx]

    def adjust(v, n, stride):
        lo = a[row, (idx - stride).clip(0, h * w - 1)]
        hi = a[row, (idx + stride).clip(0, h * w - 1)]
        offset = 0.5 * (hi - lo) / np.maximum(2 * center - lo - hi, 1e-6)
        return (v + 0.5 + np.where((v > 0) & (v < n - 1), offset.clip(-0.5, 0.5), 0)) / n

    return np.stack((adjust(x, w, 1), adjust(y, h, w)), axis=-1).reshape(*shape, 2).astype(np.float32)
