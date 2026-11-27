import torch

from cap.model import CnnLstm, decode


def describe(ids, words):
    found = []
    for k in ids:
        if k == 2:
            break
        if k >= 4:
            found.append(words[k])
    return " ".join(found)


def choose(logits, gen, temperature=0.85, top_p=0.9):
    probs, order = (logits / temperature).softmax(-1).sort(descending=True)
    probs.masked_fill_(probs.cumsum(-1) - probs >= top_p, 0)
    return order.gather(-1, torch.multinomial(probs, 1, generator=gen)).squeeze(-1)


def block_trigrams(logits, ids):
    if ids.size(-1) < 3:
        return
    spans = ids.unfold(-1, 3, 1)
    same = (spans[..., :2] == ids[..., None, -2:]).all(-1)
    banned = spans[..., 2].masked_fill(~same, 0)
    logits.scatter_(-1, banned, -torch.inf)


@torch.inference_mode()
def generate(mdl, features, mode, seed=42, steps=22):
    width = 3 if mode == "beam" else 1
    n = features.size(0)
    device = features.device
    x = features.repeat_interleave(width, 0)
    ids = torch.ones((n, width, 1), device=device, dtype=torch.long)
    score = features.new_full((n, width), -torch.inf)
    score[:, 0] = 0
    done = torch.zeros_like(score, dtype=torch.bool)
    length = torch.zeros_like(score)
    gen = torch.Generator(device=device).manual_seed(seed)
    for t in range(steps):
        logits = decode(mdl, x, ids.flatten(0, 1))[0][:, -1].clone()
        logits[:, :2] = -torch.inf
        logits[:, 3] = -torch.inf
        block_trigrams(logits, ids.flatten(0, 1))
        if t < 2:
            logits[:, 2] = -torch.inf
        lp = logits.log_softmax(-1).reshape(n, width, -1)
        lp = lp.masked_fill(done[:, :, None], -torch.inf)
        lp[:, :, 2] = torch.where(done, 0.0, lp[:, :, 2])
        if mode == "nucleus":
            nxt = choose(lp[:, 0], gen)[:, None]
            par = torch.zeros_like(nxt)
            score += lp.gather(-1, nxt[:, :, None]).squeeze(-1)
        else:
            score, flat = (lp + score[:, :, None]).flatten(1).topk(width)
            par, nxt = flat // lp.size(-1), flat % lp.size(-1)
        ids = torch.cat((ids.gather(1, par[:, :, None].expand(-1, -1, ids.size(-1))),
                         nxt[:, :, None]), -1)
        done = done.gather(1, par)
        length = length.gather(1, par) + (~done)
        done |= nxt == 2
        if done.all():
            break
    best = (score / ((5 + length) / 6).pow(0.7)).argmax(1)
    return ids[torch.arange(n, device=device), best]


@torch.inference_mode()
def encode(mdl, x):
    return mdl.encode(x) if isinstance(mdl, CnnLstm) else mdl.encoder(x).last_hidden_state
