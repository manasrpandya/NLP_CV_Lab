import numpy as np

from har.constants import labels


def score(logits, y, ms):
    pred = np.argsort(-logits, axis=-1, kind="stable")
    conf = np.zeros((len(labels), len(labels)), dtype=int)
    np.add.at(conf, (y, pred[:, 0]), 1)
    support = conf.sum(1)
    return {
        "n": len(y),
        "top1": float((pred[:, 0] == y).mean()),
        "top5": float((pred[:, :5] == y[:, None]).any(1).mean()),
        "ms": float(ms),
        "per_class": np.divide(
            conf.diagonal(), support, out=np.zeros(len(labels)), where=support > 0
        ).tolist(),
        "confusion": conf.tolist(),
    }


def small(r):
    return {k: r[k] for k in ("top1", "top5", "ms")}
