import collections
import re
import string

import numpy as np


def norm(s):
    # official squad normalisation: lowercase, drop punctuation, articles and extra spaces
    s = s.lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(p, g):
    return float(norm(p) == norm(g))


def f1(p, g):
    pt, gt = norm(p).split(), norm(g).split()
    # an empty answer on either side is all or nothing
    if not pt or not gt:
        return float(pt == gt)
    c = collections.Counter(pt) & collections.Counter(gt)
    ns = sum(c.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(pt), ns / len(gt)
    return 2 * pr * rc / (pr + rc)


def best(fn, p, golds):
    # no gold answers means the question is unanswerable and the gold is the empty string
    return max(fn(p, g) for g in (golds or [""]))


def scores(preds, golds):
    # preds: list of str, golds: list of list of str. returns per-question em and f1 arrays
    e = np.array([best(em, p, g) for p, g in zip(preds, golds)])
    f = np.array([best(f1, p, g) for p, g in zip(preds, golds)])
    return e, f


def summary(preds, golds):
    e, f = scores(preds, golds)
    has = np.array([len(g) > 0 for g in golds])
    r = {"n": len(golds), "em": 100 * e.mean(), "f1": 100 * f.mean()}
    if has.any():
        r["has_f1"] = 100 * f[has].mean()
        r["has_em"] = 100 * e[has].mean()
    if (~has).any():
        r["no_acc"] = 100 * e[~has].mean()
    return r


def pick(best_txt, diff, thr):
    # null wins when the best span does not beat the null score by more than thr
    return [t if d > thr else "" for t, d in zip(best_txt, diff)]


def tune_thr(best_txt, diff, golds, key="f1"):
    # sweep thresholds over the observed score differences, return the one with the best overall f1.
    # ties go to the middle of the plateau so the choice is not sitting on the edge of a jump.
    d = np.asarray(diff)
    _, f_ans = scores(list(best_txt), golds)
    has = np.array([len(g) > 0 for g in golds])
    # predicting null gives 1 on unanswerable and 0 on answerable, predicting the span gives f_ans
    f_null = (~has).astype(float)
    o = np.argsort(d)
    ds = d[o]
    # thr just below ds[i]: the i smallest go to null, the rest answer
    cn = np.concatenate([[0], np.cumsum(f_null[o])])
    ca = np.concatenate([[0], np.cumsum(f_ans[o])])
    tot = cn + (ca[-1] - ca)
    k = np.flatnonzero(tot == tot.max())
    k = int(k[len(k) // 2])
    cand = np.concatenate([[ds[0] - 1], (ds[:-1] + ds[1:]) / 2, [ds[-1] + 1]])
    return float(cand[k]), float(tot[k] / len(d) * 100)


def ece(p, y, nb=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * nb).astype(int), nb - 1)
    out = 0.0
    for i in range(nb):
        m = b == i
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def rel_bins(p, y, nb=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * nb).astype(int), nb - 1)
    conf = np.array([p[b == i].mean() if (b == i).any() else np.nan for i in range(nb)])
    acc = np.array([y[b == i].mean() if (b == i).any() else np.nan for i in range(nb)])
    n = np.array([(b == i).sum() for i in range(nb)])
    return conf, acc, n


def boot_ci(x, nb=1000, seed=0):
    # 95% bootstrap interval of the mean
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    m = [x[r.integers(0, len(x), len(x))].mean() for _ in range(nb)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
