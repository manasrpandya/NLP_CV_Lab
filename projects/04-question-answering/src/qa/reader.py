import numpy as np
import torch

max_len, stride, max_ans, topn = 384, 128, 30, 20


def featurize(tok, qs, ctxs, ml=max_len, st=stride):
    # question + context windows. offsets are kept for context tokens only (None elsewhere)
    enc = tok(
        [q.strip() for q in qs],
        ctxs,
        truncation="only_second",
        max_length=ml,
        stride=st,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    fs = []
    for i in range(len(enc["input_ids"])):
        sid = enc.sequence_ids(i)
        offs = [o if s == 1 else None for o, s in zip(enc["offset_mapping"][i], sid)]
        fs.append({"ids": enc["input_ids"][i], "offs": offs, "ex": enc["overflow_to_sample_mapping"][i]})
    return fs


def collate(fs, pad):
    n = max(len(f["ids"]) for f in fs)
    ids = torch.full((len(fs), n), pad, dtype=torch.long)
    am = torch.zeros((len(fs), n), dtype=torch.long)
    for i, f in enumerate(fs):
        ids[i, : len(f["ids"])] = torch.tensor(f["ids"])
        am[i, : len(f["ids"])] = 1
    return ids, am


@torch.no_grad()
def logits(mdl, fs, pad, bs=32, dev="cuda", amp=torch.float16):
    # start / end logits per feature, batches sorted by length so padding stays small
    o = np.argsort([len(f["ids"]) for f in fs])
    out = [None] * len(fs)
    for i in range(0, len(fs), bs):
        ix = o[i : i + bs]
        ids, am = collate([fs[j] for j in ix], pad)
        with torch.autocast(dev, dtype=amp, enabled=dev == "cuda"):
            r = mdl(input_ids=ids.to(dev), attention_mask=am.to(dev))
        s, e = r.start_logits.float().cpu().numpy(), r.end_logits.float().cpu().numpy()
        for k, j in enumerate(ix):
            n = len(fs[j]["ids"])
            out[j] = (s[k, :n], e[k, :n])
    return out


def spans(f, s, e, ctx, k=topn, ma=max_ans):
    # candidate (text, score) pairs from one feature, score = start logit + end logit
    si = np.argsort(s)[::-1][:k]
    ei = np.argsort(e)[::-1][:k]
    out = []
    for a in si:
        if f["offs"][a] is None:
            continue
        for b in ei:
            if f["offs"][b] is None or b < a or b - a + 1 > ma:
                continue
            out.append((ctx[f["offs"][a][0] : f["offs"][b][1]], float(s[a] + e[b])))
    return out


def decode(fs, lg, ctxs, nex, nb=5):
    # merge features of the same example. null score = lowest cls score over its windows (the usual
    # squad2 convention), spans are de-duplicated by text keeping the best score.
    cand = [dict() for _ in range(nex)]
    nul = [None] * nex
    for f, (s, e) in zip(fs, lg):
        i = f["ex"]
        z = float(s[0] + e[0])
        nul[i] = z if nul[i] is None else min(nul[i], z)
        for t, sc in spans(f, s, e, ctxs[i]):
            if t.strip() and sc > cand[i].get(t, -1e9):
                cand[i][t] = sc
    out = []
    for c, z in zip(cand, nul):
        top = sorted(c.items(), key=lambda x: -x[1])[:nb]
        b = top[0] if top else ("", -1e9)
        out.append({"best": b[0], "score": b[1], "null": z, "nb": top})
    return out


def predict(mdl, tok, exs, bs=32, dev="cuda", **kw):
    ctxs = [e["context"] for e in exs]
    fs = featurize(tok, [e["question"] for e in exs], ctxs)
    lg = logits(mdl, fs, tok.pad_token_id, bs=bs, dev=dev, **kw)
    return decode(fs, lg, ctxs, len(exs))


def diff(r):
    return np.array([x["score"] - x["null"] for x in r])
