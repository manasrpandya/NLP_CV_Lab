import numpy as np
from qa import evaluate as ev


def fake(d, gaps, txt=None):
    # one result per question: best span score = d (null = 0), runner-up gaps below it
    txt = txt or ["x"] * len(d)
    return [{"best": t, "score": float(a), "null": 0.0, "nb": [(t, float(a)), ("y", float(a - g))]}
            for a, g, t in zip(d, gaps, txt)]  # fmt: skip


def test_gap_and_share():
    r = fake([5.0, 3.0], [2.0, 20.0])
    assert np.allclose(ev.gap(r), [2.0, 10.0])
    s = ev.share(r)
    assert np.isclose(s[0], 1 / (1 + np.exp(-2.0)))
    assert s[1] > 0.99


def test_fit_conf_is_monotone_and_calibrated():
    rng = np.random.default_rng(0)
    n = 600
    has = rng.random(n) < 0.5
    d = np.where(has, rng.normal(3, 1.5, n), rng.normal(-3, 1.5, n))
    gaps = rng.uniform(0, 6, n)
    # the top span is right more often when it clearly beats the runner-up
    txt = ["x" if rng.random() < 1 / (1 + np.exp(-(g - 2))) else "z" for g in gaps]
    r = fake(d, gaps, txt)
    golds = [["x"] if h else [] for h in has]
    cal = ev.fit_conf(r, golds, 0.0)
    assert cal["a"] > 0
    p, found = ev.conf(r, 0.0, cal)
    assert ((p >= 0) & (p <= 1)).all()
    # confident answers are right more often than the unsure ones
    y = ev.correct(r, 0.0, golds)
    assert y[p > 0.9].mean() > y[p < 0.6].mean()
    assert found.mean() > 0.3
