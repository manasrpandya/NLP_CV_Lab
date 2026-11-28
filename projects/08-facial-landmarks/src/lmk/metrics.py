import numpy as np

eyes = (np.arange(60, 68), np.arange(68, 76))


def point_errors(pred, xy):
    den = np.linalg.norm(xy[..., 60, :] - xy[..., 72, :], axis=-1)
    if np.any(den <= 1e-7):
        raise ValueError("degenerate outer eye-corner distance")
    return np.linalg.norm(pred - xy, axis=-1) / den[..., None]


def scores(err, limit=0.1):
    err = np.asarray(err)
    return dict(
        n=len(err),
        nme=float(err.mean()),
        failure=float((err > limit).mean()),
        auc=float(np.maximum(1 - err / limit, 0).mean()),
    )


def ear(xy):
    p = np.stack([xy[..., i, :] for i in eyes], axis=-3)
    vert = np.linalg.norm(p[..., [1, 2, 3], :] - p[..., [7, 6, 5], :], axis=-1)
    width = np.linalg.norm(p[..., 0, :] - p[..., 4, :], axis=-1)
    return vert.mean(axis=-1) / width.clip(1e-7)


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    overlap = np.maximum(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0)
    inter = overlap.prod(axis=-1)
    return inter / (
        (a[..., 2:] - a[..., :2]).prod(axis=-1) + (b[..., 2:] - b[..., :2]).prod(axis=-1) - inter
    ).clip(1e-7)


def eye_boxes(xy):
    boxes = []
    for idx in eyes:
        p = xy[..., idx, :]
        lo, hi = p.min(axis=-2), p.max(axis=-2)
        center = (lo + hi) / 2
        side = np.maximum(hi - lo, 1e-7).max(axis=-1)[..., None]
        boxes.append(np.concatenate((center - side / 2, center + side / 2), axis=-1))
    return np.stack(boxes, axis=-2)


def match_eyes(det, ref, min_iou=0.3):
    if not len(det):
        return np.zeros(2, dtype=np.float32)
    pair = iou(np.asarray(det)[:, None], ref[None, :])
    # a rectangle can claim at most one eye
    found = np.zeros(2, dtype=np.float32)
    for _ in range(2):
        i, j = np.unravel_index(pair.argmax(), pair.shape)
        if pair[i, j] < min_iou:
            break
        found[j] = pair[i, j]
        pair[i, :] = 0
        pair[:, j] = 0
    return found
