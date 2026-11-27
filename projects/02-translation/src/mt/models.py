import torch
from torch import nn

from mt.data import pad


class Gru(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=pad)
        self.enc = nn.GRU(d, d, batch_first=True, bidirectional=True)
        self.key = nn.Linear(2 * d, d, bias=False)
        self.query = nn.Linear(d, d, bias=False)
        self.energy = nn.Linear(d, 1, bias=False)
        self.init = nn.Linear(2 * d, d)
        self.dec = nn.GRUCell(3 * d, d)
        self.out = nn.Linear(3 * d, vocab)

    def encode(self, x):
        mask = x.eq(pad)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(x), (~mask).sum(1).cpu(), batch_first=True, enforce_sorted=False
        )
        h, s = self.enc(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        return h, self.key(h), mask, self.init(torch.cat(s.unbind(), 1)).tanh()

    def step(self, enc, s, y):
        h, k, mask, _ = enc
        e = self.energy((k + self.query(s)[:, None]).tanh()).squeeze(-1)
        a = e.masked_fill(mask, -torch.inf).softmax(-1)
        c = torch.bmm(a[:, None], h).squeeze(1)
        s = self.dec(torch.cat((self.emb(y), c), -1), s)
        return self.out(torch.cat((s, c), -1)), s, a

    def forward(self, x, y):
        enc = self.encode(x)
        s = enc[-1]
        logits = []
        for token in y.unbind(1):
            out, s, _ = self.step(enc, s, token)
            logits.append(out)
        return torch.stack(logits, 1)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.cross = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(3))
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(0.1)

    def forward(self, y, h, mask, causal, attn):
        q = self.ln[0](y)
        v, _ = self.self_attn(q, q, q, attn_mask=causal, need_weights=False)
        y = y + self.drop(v)
        v, a = self.cross(self.ln[1](y), h, h, key_padding_mask=mask, need_weights=attn)
        y = y + self.drop(v)
        return y + self.drop(self.ff(self.ln[2](y))), a


class Transformer(nn.Module):
    def __init__(self, vocab, d, layers=3, heads=4, max_len=256):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=pad)
        self.pos = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(0.1)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, norm_first=True),
            layers,
            norm=nn.LayerNorm(d),
            enable_nested_tensor=False,
        )
        self.dec = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab)

    def embed(self, x):
        return self.drop(self.emb(x) + self.pos(torch.arange(x.size(1), device=x.device)))

    def encode(self, x):
        mask = x.eq(pad)
        return self.enc(self.embed(x), src_key_padding_mask=mask), mask

    def decode(self, enc, y, attn=False, last_only=False):
        h, mask = enc
        y = self.embed(y)
        causal = torch.ones((y.size(1), y.size(1)), device=y.device, dtype=torch.bool).triu(1)
        for i, layer in enumerate(self.dec):
            y, a = layer(y, h, mask, causal, attn and i == len(self.dec) - 1)
        if last_only:
            y = y[:, -1:]
        return self.out(self.ln(y)), a

    def forward(self, x, y):
        return self.decode(self.encode(x), y)[0]


def build(kind, vocab, d):
    return {"gru": Gru, "transformer": Transformer}[kind](vocab, d)
