import numpy as np
from labcore import dump
from sklearn.linear_model import LogisticRegression

from qa import data, metrics, retrieve
from qa.runs import get, readers

sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))  # noqa: E731


def arrs(r):
    return [x["best"] for x in r], np.array([x["score"] - x["null"] for x in r])


def gap(r):
    # best minus second best candidate score, capped. one candidate only counts as a clear win
    out = []
    for x in r:
        s = [v for _, v in x["nb"]]
        out.append(min(s[0] - s[1], 10.0) if len(s) > 1 else 10.0)
    return np.array(out)


def share(r):
    # raw confidence of the top span among the n-best, plain softmax
    out = []
    for x in r:
        s = np.array([v for _, v in x["nb"]])
        e = np.exp(s - s.max())
        out.append(e[0] / e.sum() if len(s) else 0.0)
    return np.array(out)


def logit_fit(x, y):
    # one-feature logistic regression. a single-class target gets a flat, confident fit instead of an error
    y = np.asarray(y).astype(bool)
    if y.all() or not y.any():
        return 0.0, 5.0 if y.all() else -5.0
    m = LogisticRegression(C=100).fit(np.asarray(x)[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def fit_conf(r, golds, thr):
    # two small logistic fits on the tuning half: p(answerable | span-vs-null score) and
    # p(top span right | gap to the runner-up). returns the four coefficients
    b, d = arrs(r)
    has = np.array([len(g) > 0 for g in golds])
    a, b_ = logit_fit(d, has)
    _, f = metrics.scores(b, golds)
    m = has & (d > thr)
    c, d_ = logit_fit(gap(r)[m], f[m] >= 0.5)
    return {"a": a, "b": b_, "c": c, "d": d_}


def conf(r, thr, cal=None):
    # confidence that the final prediction is right. raw = plain sigmoid / softmax, cal = the fits above
    b, d = arrs(r)
    if cal is None:
        pa, ps = sig(d), share(r)
    else:
        pa, ps = sig(cal["a"] * d + cal["b"]), sig(cal["c"] * gap(r) + cal["d"])
    return np.where(d > thr, pa * ps, 1 - pa), d > thr


def correct(r, thr, golds):
    b, d = arrs(r)
    pred = metrics.pick(b, d, thr)
    _, f = metrics.scores(pred, golds)
    return np.array([(f_ >= 0.5) if p else (len(g) == 0) for p, g, f_ in zip(pred, golds, f)]).astype(float)


def one(key, tune, test):
    # tune the null threshold on one half of dev, report on the other (halves split by article)
    # squad 1.1 models never learnt to say no, their null score means nothing so as-is they always answer
    base_thr = -1e9 if key == "distilbert" else 0.0
    ids = {e["id"] for e in tune}
    r = get(key, "dev")
    rt = [x for x in r if x["id"] in ids]
    ex = [x for x in r if x["id"] not in ids]
    gt, ge = [e["answers"] for e in tune], [e["answers"] for e in test]
    bt, dt = arrs(rt)
    be, de = arrs(ex)
    thr, ftune = metrics.tune_thr(bt, dt, gt)
    res = {
        "asis": metrics.summary(metrics.pick(be, de, base_thr), ge),
        "tuned": metrics.summary(metrics.pick(be, de, thr), ge),
        "thr": thr,
        "tune_f1": ftune,
    }
    _, f = metrics.scores(metrics.pick(be, de, thr), ge)
    res["tuned"]["f1_ci"] = [100 * v for v in metrics.boot_ci(f)]
    # sweep for the has/no trade-off figure
    ths = np.linspace(np.percentile(de, 1), np.percentile(de, 99), 60)
    res["sweep"] = [{"thr": float(t), **metrics.summary(metrics.pick(be, de, t), ge)} for t in ths]
    cal = fit_conf(rt, gt, thr)
    res["cal"] = cal
    y = correct(ex, thr, ge)
    for nm, c in [("raw", None), ("cal", cal)]:
        p, _ = conf(ex, thr, c)
        res[f"ece_{nm}"] = metrics.ece(p, y)
        cf, ac, n = metrics.rel_bins(p, y)
        res[f"rel_{nm}"] = {"conf": cf.tolist(), "acc": ac.tolist(), "n": n.tolist()}
    return res


def ood(key, thr):
    out = {}
    for s in data.ood_sets:
        r = get(key, s)
        g = [x["answers"] for x in data.load_mrqa(s)]
        b, d = arrs(r)
        out[s] = {
            "forced": metrics.summary(b, g),
            "thr": metrics.summary(metrics.pick(b, d, thr), g),
            "abstain": float((d <= thr).mean() * 100),
        }
    return out


def baseline(tune, test):
    tr = data.load_squad("train")
    sp = retrieve.sentpick(sorted({e["context"] for e in tr}))

    def run(exs):
        r = [sp(e["question"], e["context"]) for e in exs]
        return [t for t, _ in r], np.array([s for _, s in r])

    bt, st = run(tune)
    be, se = run(test)
    gt, ge = [e["answers"] for e in tune], [e["answers"] for e in test]
    thr, _ = metrics.tune_thr(bt, st, gt)
    res = {
        "asis": metrics.summary(be, ge),
        "tuned": metrics.summary(metrics.pick(be, se, thr), ge),
        "thr": thr,
    }
    # same recipe on the mrqa sets, sentence answers are scored against the short gold spans
    res["ood"] = {}
    for s in data.ood_sets:
        ex = data.load_mrqa(s)
        b, d = run(ex)
        res["ood"][s] = {"forced": metrics.summary(b, [e["answers"] for e in ex])}
    return res


def per_f1(key, thr, test):
    ids = {e["id"] for e in test}
    b, d = arrs([x for x in get(key, "dev") if x["id"] in ids])
    return metrics.scores(metrics.pick(b, d, thr), [e["answers"] for e in test])[1]


def paired(m, test):
    # paired bootstrap of the f1 difference, same resampled questions for both models
    out = {}
    for a, b in [("student", "student-hard"), ("student", "roberta-base"), ("student", "tinyroberta")]:
        if a in m and b in m:
            x = 100 * (per_f1(a, m[a]["thr"], test) - per_f1(b, m[b]["thr"], test))
            out[f"{a}|{b}"] = {"diff": float(x.mean()), "ci": list(metrics.boot_ci(x, nb=10000))}
            print(a, "-", b, out[f"{a}|{b}"], flush=True)
    return out


def main():
    dev = data.load_squad("validation")
    tune, test = data.halves(dev)
    print(len(tune), len(test))
    m = {"baseline": baseline(tune, test)}
    for k in readers:
        try:
            r = one(k, tune, test)
            r["ood"] = ood(k, r["thr"])
        except FileNotFoundError:
            continue
        r["label"], r["params_m"] = readers[k][1], readers[k][2]
        m[k] = r
        print(
            k,
            {a: round(v, 1) for a, v in r["tuned"].items() if a in ("em", "f1", "has_f1", "no_acc")},
            round(r["ece_raw"], 3),
            round(r["ece_cal"], 3),
            flush=True,
        )
    dump(paired(m, test), "results/paired.json")
    dump(m, "results/metrics.json")


if __name__ == "__main__":
    main()
