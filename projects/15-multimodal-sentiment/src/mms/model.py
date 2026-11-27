import math

import torch
from torch import nn

clip_scale = math.sqrt(512)


class Probe(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.head = nn.Linear(dim, 3)

    def forward(self, x):
        return self.head(x)


class Early(nn.Module):
    def __init__(self, with_tweet=False):
        super().__init__()
        self.with_tweet = with_tweet
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1027 if with_tweet else 1024, 48),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(48, 3),
        )

    def forward(self, caption, image, tweet):
        xs = [caption * clip_scale, image * clip_scale]
        if self.with_tweet:
            xs.append(tweet)
        return self.head(torch.cat(xs, dim=-1))


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = Probe(3)
        self.image = Probe(512)
        self.gate = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1030, 48),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(48, 1),
        )
        self.register_buffer("text_temp", torch.ones(1))
        self.register_buffer("image_temp", torch.ones(1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, caption, image, tweet):
        im = image * clip_scale
        t = self.text(tweet) / self.text_temp
        i = self.image(im) / self.image_temp
        z = torch.cat([caption * clip_scale, im, t, i], dim=-1)
        w = self.gate(z).sigmoid()
        return t, i, w * t + (1 - w) * i, w
