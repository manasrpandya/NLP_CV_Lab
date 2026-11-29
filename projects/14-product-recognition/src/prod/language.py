import argparse
import math
from collections import Counter

import numpy as np
import torch
from labcore import seed_all
from sacrebleu import corpus_bleu
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, TensorDataset

from .data import image, read, root, square, words
from .models import Title
from .recognise import guesses, save, targets

pad, bos, eos, unk = range(4)
max_tokens = 16
special = ["<pad>", "<bos>", "<eos>", "<unk>"]
aliases = {
    "grey": ("gray",),
    "tshirts": ("tshirt", "t shirt", "t shirts", "tee", "tees"),
    "men": ("mens", "men's"),
    "women": ("womens", "women's"),
    "boys": ("boy", "boys'"),
    "girls": ("girl", "girls'"),
    "unisex": ("gender neutral",),
    "navy blue": ("navy",),
    "off white": ("offwhite",),
    "multi": ("multicolor", "multicolour"),
    "sarees": ("sari", "saris"),
    "jeans": ("denim jeans",),
    "sports shoes": ("running shoes",),
    "flip flops": ("flip flop",),
    "track pants": ("trackpants", "track pant"),
    "watches": ("watch",),
    "dresses": ("dress",),
    "sunglasses": ("sunglass",),
}
ref_repo = "Salesforce/blip-image-captioning-base"


def template(values):
    _, kind, colour, gender, _ = values
    return f"{gender} {colour} {kind}"


def lexicon(labels):
    out = []
    for field in (1, 2, 3):
        for idx, label in enumerate(labels[field]):
            key = label.casefold()
            extra = (key[:-1],) if field == 1 and key.endswith("s") and not key.endswith("ss") else ()
            phrases = {tuple(words(p)) for p in (key, *extra, *aliases.get(key, ()))}
            out.extend([list(phrase), field, idx] for phrase in sorted(phrases) if phrase)
    return sorted(out, key=lambda item: -len(item[0]))


def matches(text, lex):
    tok = words(text)
    out = []
    i = 0
    while i < len(tok):
        for phrase, field, idx in lex:
            if tok[i : i + len(phrase)] == phrase:
                out.append((phrase, field, idx))
                i += len(phrase)
                break
        else:
            i += 1
    return out


def guarded(text, attrs, labels, lex):
    seen = set()
    keep = []
    for phrase, field, idx in matches(text, lex):
        if idx != attrs[field]:
            break
        if field not in seen:
            keep.extend(phrase)
            seen.add(field)
    else:
        if seen == {1, 2, 3}:
            return " ".join(keep)
    return template([group[i] for group, i in zip(labels, attrs, strict=True)])


def consistency(texts, attrs, labels):
    conflict = covered = count = 0
    lex = lexicon(labels)
    for text, row in zip(texts, attrs, strict=True):
        seen = {(field, idx) for _, field, idx in matches(text, lex)}
        conflict += any(idx != row[field] for field, idx in seen)
        covered += bool(seen)
        count += sum(idx == row[field] for field, idx in seen)
    return {
        "contradiction": conflict / len(texts),
        "mention": covered / len(texts),
        "attribute_coverage": count / (3 * len(texts)),
    }


def ngrams(text, n):
    tok = words(text)
    return Counter(tuple(tok[i : i + n]) for i in range(len(tok) - n + 1))


def cider(hyp, ref):
    scores = []
    for n in range(1, 5):
        refs = [ngrams(r, n) for r in ref]
        df = Counter(k for r in refs for k in r)

        def vec(counts, df=df):
            return {k: v * math.log(len(ref) / max(1, df[k])) for k, v in counts.items()}

        for h, r in zip(hyp, refs, strict=True):
            x, y = vec(ngrams(h, n)), vec(r)
            norm = math.hypot(*x.values()) * math.hypot(*y.values())
            scores.append(sum(v * y.get(k, 0) for k, v in x.items()) / norm if norm else 0)
    return 10 * float(np.mean(scores))


def evaluate(hyp, ref, attrs, labels):
    return {
        "bleu": corpus_bleu(hyp, [ref], lowercase=True).score,
        "cider": cider(hyp, ref),
        **consistency(hyp, attrs, labels),
    }


def tokens(rows, vocab):
    index = {word: i for i, word in enumerate(vocab)}
    output = torch.full((len(rows), max_tokens + 1), pad, dtype=torch.long)
    for j, row in enumerate(rows):
        seq = [bos, *[index.get(w, unk) for w in words(row[1])[: max_tokens - 1]], eos]
        output[j, : len(seq)] = torch.tensor(seq)
    return output


def matrices(pred, true, sizes):
    out = []
    for p, t, n in zip(pred.T, true.T, sizes, strict=True):
        cm = torch.bincount(t * n + p, minlength=n * n).reshape(n, n).float()
        cm += torch.eye(n)
        out.append(cm / cm.sum(dim=1, keepdim=True))
    return out


def fit(rows, y, pred, labels, dev):
    sizes = [len(group) for group in labels]
    count = Counter(word for row in rows[0] for word in words(row[1]))
    vocab = special + [word for word, n in count.most_common(2400) if n >= 2]
    train_tokens, val_tokens = [tokens(r, vocab) for r in rows[:2]]
    cms = matrices(pred[0], y[1], sizes)
    train = DataLoader(TensorDataset(y[0], train_tokens), batch_size=128, shuffle=True)
    mdl = Title(sizes, len(vocab)).to(dev)
    opt = torch.optim.AdamW(mdl.parameters(), lr=0.003)
    best_loss = float("inf")
    best = None
    for ep in range(22):
        mdl.train()
        for attrs, seq in train:
            noisy = torch.stack(
                [
                    torch.multinomial(cm[a], num_samples=1).squeeze(1)
                    for cm, a in zip(cms, attrs.T, strict=True)
                ],
                dim=1,
            )
            attrs = torch.where(torch.rand(len(attrs), 1) < 0.5, noisy, attrs).to(dev)
            seq = seq.to(dev)
            opt.zero_grad(set_to_none=True)
            logits, _ = mdl(attrs, seq[:, :-1])
            loss = cross_entropy(logits.transpose(1, 2), seq[:, 1:], ignore_index=pad)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1)
            opt.step()
        mdl.eval()
        with torch.inference_mode():
            total_loss = 0
            total_tokens = 0
            for attrs, seq in zip(pred[0].split(128), val_tokens.split(128), strict=True):
                seq = seq.to(dev)
                logits, _ = mdl(attrs.to(dev), seq[:, :-1])
                total_loss += cross_entropy(
                    logits.transpose(1, 2), seq[:, 1:], ignore_index=pad, reduction="sum"
                ).item()
                total_tokens += int((seq[:, 1:] != pad).sum())
            score = total_loss / total_tokens
        if score < best_loss:
            best_loss = score
            best = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        print(f"title {ep + 1}/22: validation loss {score:.4f}", flush=True)
    mdl.load_state_dict(best)
    return mdl, vocab


def generate(mdl, attrs, vocab, dev):
    titles = []
    with torch.inference_mode():
        for a in attrs.split(128):
            a = a.to(dev)
            x = torch.full((len(a), 1), bos, dtype=torch.long, device=dev)
            state = None
            seq = []
            for _ in range(max_tokens):
                logits, state = mdl(a, x, state)
                logits[..., [pad, bos, unk]] = -torch.inf
                x = logits.argmax(dim=-1)
                seq.append(x)
            for ids in torch.cat(seq, 1).tolist():
                end = ids.index(eos) if eos in ids else len(ids)
                titles.append(" ".join(vocab[i] for i in ids[:end]))
    return titles


def reference(rows, dev):
    from transformers import BlipForConditionalGeneration, BlipProcessor

    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    proc = BlipProcessor.from_pretrained(ref_repo)
    mdl = BlipForConditionalGeneration.from_pretrained(ref_repo, torch_dtype=dtype).to(dev).eval()
    caps = []
    with torch.inference_mode():
        for i in range(0, len(rows), 16):
            x = proc(images=[square(image(r)) for r in rows[i : i + 16]], return_tensors="pt").to(dev, dtype)
            out = mdl.generate(**x, max_new_tokens=max_tokens, num_beams=1)
            caps.extend(proc.batch_decode(out, skip_special_tokens=True))
    return caps


def run(stage):
    seed_all(14)
    torch.set_num_threads(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds, labels = read()
    sizes = [len(group) for group in labels]
    if stage == "reference":
        save(reference(folds[-1], dev), root / "reference.pt")
        return
    y = targets(folds)
    probe = torch.load(root / "probe.pt")
    pred = [guesses(p, sizes) for p in probe["logits"]]
    mdl, vocab = fit(folds, y, pred, labels, dev)
    captions = generate(mdl, pred[-1], vocab, dev)
    save({"model": mdl.cpu().state_dict(), "vocab": vocab, "captions": captions}, root / "title.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("title", "reference"))
    run(p.parse_args().stage)
