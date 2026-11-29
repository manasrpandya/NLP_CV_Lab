import torch
from torch import nn

from har.constants import dim, labels, nframes

width = 96


class Frame(nn.Module):
    def __init__(self):
        super().__init__()
        self.classify = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, len(labels)))

    def forward(self, x):
        return self.classify(x)


class Mean(nn.Module):
    def __init__(self):
        super().__init__()
        self.classify = Frame()

    def forward(self, x):
        return self.classify(x.mean(dim=1))


class Gru(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.gru = nn.GRU(width, width, batch_first=True)
        self.classify = nn.Linear(width, len(labels))

    def forward(self, x):
        seq = self.proj(x)
        h0 = seq.new_zeros(1, seq.size(0), width)
        seq, _ = self.gru(seq, h0)
        return self.classify(seq[:, -1])


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2 * width, width),
        )

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, t, 3, 4, width // 4).permute(2, 0, 3, 1, 4).unbind(0)
        attn = (q @ k.transpose(-1, -2) * (width // 4) ** -0.5).softmax(dim=-1)
        x = x + self.proj((attn @ v).transpose(1, 2).reshape(b, t, width))
        return x + self.ff(x)


class TemporalTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.pos = nn.Parameter(torch.zeros(1, nframes, width))
        nn.init.normal_(self.pos, std=0.02)
        self.block = Block()
        self.classify = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(labels)))

    def forward(self, x):
        x = self.proj(x) + self.pos[:, : x.size(1)]
        return self.classify(self.block(x).mean(dim=1))


models = {"frame": Frame, "mean": Mean, "gru": Gru, "transformer": TemporalTransformer}
deployable = ("mean", "gru", "transformer")
