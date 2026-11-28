import math
import re
from collections import Counter

import numpy as np

stop = set(
    "a an the of in on at to for from by with and or is are was were be been it its this that as which "
    "who whom what when where why how did do does".split()
)


def chunk(text, w=100, st=50):
    # overlapping windows of w words, moved st words at a time. returns char ranges into the text
    ws = [m.span() for m in re.finditer(r"\S+", text)]
    if not ws:
        return []
    out, i = [], 0
    while True:
        j = min(i + w, len(ws))
        out.append({"start": ws[i][0], "end": ws[j - 1][1], "text": text[ws[i][0] : ws[j - 1][1]]})
        if j == len(ws):
            return out
        i += st


def toks(s):
    return [t for t in re.findall(r"\w+", s.lower()) if t not in stop]


class bm25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.tf = [Counter(toks(d)) for d in docs]
        self.dl = np.array([sum(c.values()) for c in self.tf], float)
        self.avg = max(self.dl.mean(), 1e-9)
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}
        self.k1, self.b = k1, b

    def score(self, q):
        out = np.zeros(len(self.tf))
        for t in set(toks(q)):
            if t not in self.idf:
                continue
            f = np.array([c.get(t, 0) for c in self.tf], float)
            out += (
                self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl / self.avg))
            )
        return out


def sents(text):
    # crude splitter, good enough for wikipedia-style prose. returns (start, end) char ranges
    out, pos = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n{2,}", text):
        if m.start() > pos:
            out.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        out.append((pos, len(text)))
    return out


def top_k(sc, k):
    return list(np.argsort(-sc, kind="stable")[:k])


def covers(c, spans):
    # does chunk c fully contain at least one gold span
    return any(c["start"] <= s and e <= c["end"] for s, e in spans)


def recall(ranked, chunks, qs, ks):
    # ranked: per question, chunk indices best first. chunks: per question, that question's chunk list.
    # only answerable questions count.
    out = {k: [] for k in ks}
    for r, cs, q in zip(ranked, chunks, qs):
        if not q["spans"]:
            continue
        for k in ks:
            out[k].append(float(any(covers(cs[i], q["spans"]) for i in r[:k])))
    return {k: float(np.mean(v)) for k, v in out.items()}


class dense:
    # small bi-encoder (all-MiniLM-L6-v2 style: mean pooling + l2 norm), same recipe as transformers.js
    def __init__(self, name="sentence-transformers/all-MiniLM-L6-v2", dev="cpu"):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.mdl = AutoModel.from_pretrained(name).eval().to(dev)
        self.dev = dev

    def enc(self, xs, bs=64):
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(xs), bs):
                b = self.tok(
                    xs[i : i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt"
                )
                h = self.mdl(**{k: v.to(self.dev) for k, v in b.items()}).last_hidden_state
                m = b["attention_mask"].to(self.dev).unsqueeze(-1).float()
                e = (h * m).sum(1) / m.sum(1)
                out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out)


class sentpick:
    # non-neural baseline: bm25 over the sentences of one passage, idf from a background corpus of sentences.
    # returns the best sentence as the answer and its score (used as the abstain signal)
    def __init__(self, corpus, k1=1.2, b=0.75):
        df = Counter()
        n = 0
        tot = 0
        for c in corpus:
            for a, e in sents(c):
                t = toks(c[a:e])
                df.update(set(t))
                n += 1
                tot += len(t)
        self.idf = {t: math.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}
        self.n, self.avg, self.k1, self.b = n, tot / n, k1, b

    def __call__(self, q, ctx):
        qt = set(toks(q))
        best, bs = "", -1.0
        for a, e in sents(ctx):
            t = toks(ctx[a:e])
            c = Counter(t)
            s = sum(
                self.idf.get(w, math.log(1 + self.n))
                * c[w]
                * (self.k1 + 1)
                / (c[w] + self.k1 * (1 - self.b + self.b * len(t) / self.avg))
                for w in qt
                if w in c
            )
            if s > bs:
                best, bs = ctx[a:e], s
        return best, bs
