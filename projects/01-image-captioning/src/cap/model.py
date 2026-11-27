import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel, VisionEncoderDecoderModel, ViTModel

encoder_id = "WinKawaks/vit-tiny-patch16-224"


class SoftAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.image = nn.Linear(dim, dim)
        self.state = nn.Linear(dim, dim)
        self.score = nn.Linear(dim, 1)

    def forward(self, x, proj, h):
        a = self.score(torch.tanh(proj + self.state(h)[:, None])).squeeze(-1).softmax(-1)
        return torch.bmm(a[:, None], x).squeeze(1), a


class CnnLstm(nn.Module):
    def __init__(self, n, dim=192):
        super().__init__()
        layers = []
        cin = 3
        for cout in [32, 64, 96, dim]:
            layers.extend(
                [nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU()]
            )
            cin = cout
        self.cnn = nn.Sequential(*layers)
        self.attn = SoftAttention(dim)
        self.init = nn.Linear(dim, 2 * dim)
        self.gate = nn.Linear(dim, dim)
        self.emb = nn.Embedding(n, dim, padding_idx=0)
        self.cell = nn.LSTMCell(2 * dim, dim)
        self.drop = nn.Dropout(0.25)
        self.head = nn.Linear(dim, n)

    def encode(self, x):
        return self.cnn(x).flatten(2).transpose(1, 2)

    def decode(self, x, ids, maps=False, state=None, proj=None):
        if state is None:
            state = self.init(x.mean(1)).chunk(2, -1)
        if proj is None:
            proj = self.attn.image(x)
        logits, attn = [], []
        for emb in self.emb(ids).unbind(1):
            h, c = state
            ctx, a = self.attn(x, proj, h)
            ctx = ctx * self.gate(h).sigmoid()
            state = self.cell(torch.cat((emb, ctx), -1), (h, c))
            logits.append(self.head(self.drop(state[0])))
            if maps:
                attn.append(a)
        return torch.stack(logits, 1), torch.stack(attn, 1) if maps else None

    def forward(self, x, ids):
        return self.decode(self.encode(x), ids)[0]


def make_vit(n, encoder=encoder_id):
    enc = ViTModel.from_pretrained(encoder, add_pooling_layer=False)
    dec = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=n,
            n_positions=32,
            n_embd=192,
            n_layer=4,
            n_head=4,
            is_decoder=True,
            add_cross_attention=True,
            use_cache=False,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            attn_implementation="eager",
        )
    )
    mdl = VisionEncoderDecoderModel(encoder=enc, decoder=dec)
    mdl.config.pad_token_id = 0
    mdl.config.decoder_start_token_id = 1
    mdl.config.eos_token_id = 2
    mdl.generation_config.pad_token_id = 0
    mdl.generation_config.decoder_start_token_id = 1
    mdl.generation_config.eos_token_id = 2
    mdl.encoder.requires_grad_(False).eval()
    return mdl


def load_model(path, kind, device):
    if kind == "vit":
        mdl = VisionEncoderDecoderModel.from_pretrained(
            path,
            attn_implementation="eager",
        )
        mdl.encoder.pooler = None
    else:
        ck = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        mdl = CnnLstm(ck["n"])
        mdl.load_state_dict(ck["model"])
    return mdl.to(device).eval()


def decode(mdl, x, ids, maps=False):
    if isinstance(mdl, CnnLstm):
        return mdl.decode(x, ids, maps=maps)
    out = mdl.decoder(ids, encoder_hidden_states=x, output_attentions=maps, use_cache=False)
    a = out.cross_attentions[-1].mean(1)[:, :, 1:] if maps else None
    return out.logits, a
