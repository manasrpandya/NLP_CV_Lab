import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class Probe(nn.Linear):
    def __init__(self, sizes):
        super().__init__(512, sum(sizes))


def mobile(sizes, pretrained=True):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    net = mobilenet_v3_small(weights=weights)
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, sum(sizes))
    return net


class Title(nn.Module):
    def __init__(self, sizes, vocab_size, width=128):
        super().__init__()
        self.register_buffer("offsets", torch.tensor([0, *torch.tensor(sizes).cumsum(0).tolist()[:-1]]))
        self.attrs = nn.Embedding(sum(sizes), width // 2)
        self.tokens = nn.Embedding(vocab_size, width, padding_idx=0)
        self.init = nn.Linear(len(sizes) * (width // 2), width)
        self.gru = nn.GRU(width * 2, width, batch_first=True)
        self.out = nn.Linear(width, vocab_size)

    def context(self, attrs):
        return self.init(self.attrs(attrs + self.offsets).flatten(1)).tanh().unsqueeze(0)

    def forward(self, attrs, tokens, state=None):
        context = self.context(attrs)
        emb = self.tokens(tokens)
        cond = context.transpose(0, 1).expand(-1, emb.shape[1], -1)
        seq, state = self.gru(torch.cat([emb, cond], dim=-1), context if state is None else state)
        return self.out(seq), state


class TitleStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, attrs, token, state, first):
        context = self.model.context(attrs)
        logits, next_state = self.model(attrs, token, state * (1 - first) + context * first)
        return logits[:, 0, :], next_state
