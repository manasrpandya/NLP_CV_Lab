import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from labcore import dump, load

from lmk.data import attrs, crop, here, image, indexes, root, size, split_idx
from lmk.infer import PipNet, detect_eyes, detect_faces, haar, in_frames, landmarks, load_detector, session
from lmk.metrics import ear, eye_boxes, iou, match_eyes, point_errors, scores

res = here / "results"
runs = here / "runs"


def sides(overlap):
    good = overlap > 0
    return dict(
        images=len(overlap),
        eyes=overlap.size,
        recall=good.mean(),
        both=good.all(-1).mean(),
        at_least_one=good.any(-1).mean(),
        mean_iou=overlap.mean(),
        matched_iou=overlap[good].mean() if good.any() else None,
    )


def summarize(xy, flags, preds, haar_iou):
    by_pt = {name: point_errors(pred, xy) for name, pred in preds.items()}
    masks = dict(all=np.ones(len(xy), bool), **dict(zip(attrs, flags.T, strict=True)))
    methods = {
        name: {subset: scores(err[idx].mean(-1)) for subset, idx in masks.items()}
        for name, err in by_pt.items()
    }
    ours_iou = np.array(
        [match_eyes(d, r) for d, r in zip(eye_boxes(preds["ours"]), eye_boxes(xy), strict=True)]
    )
    eyes = {
        subset: {"haar": sides(haar_iou[idx]), "ours": sides(ours_iou[idx])} for subset, idx in masks.items()
    }
    return dict(landmarks=methods, eyes=eyes), by_pt


def reference(ims, xy, names, frames):
    eye_ref = eye_boxes(xy * ims.shape[1])
    cascade = haar()
    start = time.perf_counter()
    overlaps = np.array([match_eyes(detect_eyes(cascade, im), b) for im, b in zip(ims, eye_ref, strict=True)])
    print("haar", round(time.perf_counter() - start, 1), sides(overlaps), flush=True)
    pip = PipNet()
    start = time.perf_counter()
    banks, paths = indexes()
    try:
        preds = np.array([pip(crop(image(n, paths), f, n=256)) for n, f in zip(names, frames, strict=True)])
    finally:
        for bank in banks:
            bank.close()
    print(
        "pipnet", round(time.perf_counter() - start, 1), scores(point_errors(preds, xy).mean(-1)), flush=True
    )
    np.savez(runs / "reference.npz", haar=overlaps, pipnet=preds)


def match_faces(dets, boxes):
    matched = {}
    if not len(dets):
        return matched
    overlap = iou(dets[:, None], boxes[None, :])
    while overlap.max() >= 0.5:
        i, j = np.unravel_index(overlap.argmax(), overlap.shape)
        matched[j] = i
        overlap[i, :] = 0
        overlap[:, j] = 0
    return matched


def detector_test(mdl, det, names, frames, boxes, xy, flags):
    # selection by image filename, without using the landmarks or method scores
    images = np.random.default_rng(8).choice(np.unique(names), size=400, replace=False)
    hit = np.zeros(len(names), bool)
    err = np.zeros(len(names))
    banks, paths = indexes()
    try:
        for name in images:
            rows = np.flatnonzero(names == name)
            im = image(name, paths)
            found = detect_faces(det, im)
            pairs = match_faces(found, boxes[rows])
            if not pairs:
                continue
            idx = rows[list(pairs)]
            pred = in_frames(mdl, im, found[list(pairs.values())])
            labels = xy[idx] * frames[idx, None, 2:] + frames[idx, None, :2]
            err[idx] = point_errors(pred, labels).mean(-1)
            hit[idx] = True
    finally:
        for bank in banks:
            bank.close()
    sample = np.isin(names, images)
    out = {}
    for name, mask in [("all", sample), *zip(attrs, flags.T & sample, strict=True)]:
        detected = hit & mask
        out[name] = dict(
            n=int(mask.sum()),
            matched=int(detected.sum()),
            recall=hit[mask].mean(),
            **{k: v for k, v in scores(err[detected]).items() if k != "n"},
        )
    return dict(images=len(images), subsets=out)


def eye_state(mdl, det, cew_dir):
    rng = np.random.default_rng(8)
    rows = []
    for folder in ("ClosedFace", "OpenFace"):
        files = sorted((cew_dir / folder).glob("*.jpg"))
        if len(files) < 160:
            raise ValueError(f"expected at least 160 {folder} images")
        for i, p in enumerate(rng.choice(files, 160, replace=False)):
            im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            direct = cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR)
            ratio = float(ear(landmarks(mdl, direct[None])).mean())
            found = detect_faces(det, im)
            detected = None
            if len(found):
                largest = np.argmax(np.prod(found[:, 2:] - found[:, :2], axis=-1))
                detected = float(ear(in_frames(mdl, im, found[largest : largest + 1])).mean())
            rows.append(
                dict(name=p.name, closed=folder == "ClosedFace", cal=i < 80, ear=ratio, detected_ear=detected)
            )
    cal = [r for r in rows if r["cal"]]
    y = np.array([r["closed"] for r in cal])
    s = np.array([r["ear"] for r in cal])
    options = np.arange(0.04, 0.351, 0.005)
    ba = [((s[y] < t).mean() + (s[~y] >= t).mean()) / 2 for t in options]
    threshold = round(float(options[np.argmax(ba)]), 3)
    out = dict(threshold=threshold, cal_balanced=max(ba), cal_n=len(cal))
    for key, metric in (("crops", "ear"), ("full_pipeline", "detected_ear")):
        test = {}
        for cls in ("closed", "open"):
            subset = [r for r in rows if not r["cal"] and r["closed"] == (cls == "closed")]
            scored = [r for r in subset if r[metric] is not None]
            correct = sum((r[metric] < threshold) == r["closed"] for r in scored)
            test[cls] = dict(n=len(subset), scored=len(scored), correct=correct, recall=correct / len(scored))
        test["balanced"] = (test["closed"]["recall"] + test["open"]["recall"]) / 2
        test["all_correct"] = (test["closed"]["correct"] + test["open"]["correct"]) / 160
        out[key] = test
    dump(rows, res / "cew-scores.json")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--cew", type=Path, default=root / "dataset_B_FacialImages")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    with np.load(root / "test.npz") as b:
        ims, xy, names, flags, frames, boxes = (
            b[n] for n in ("ims", "xy", "names", "flags", "frames", "boxes")
        )
    runs.mkdir(exist_ok=True)
    ref_path = runs / "reference.npz"
    if a.reference or not ref_path.is_file():
        reference(ims, xy, names, frames)
    if a.reference:
        return

    net = session(here / "ckpt" / "landmarks.onnx")
    ours = np.concatenate([landmarks(net, ims[i : i + 20]) for i in range(0, len(ims), 20)])
    with np.load(root / "train.npz") as b:
        tr, _ = split_idx(b["names"])
        avg = b["xy"][tr].mean(0)
    with np.load(ref_path) as ref:
        results, errors = summarize(
            xy, flags, {"ours": ours, "mean_shape": avg, "pipnet": ref["pipnet"]}, ref["haar"]
        )
    np.savez(runs / "predictions.npz", ours=ours, **{f"err_{k}": v for k, v in errors.items()})
    dump(results, res / "wflw.json")
    print({n: v["all"] for n, v in results["landmarks"].items()}, flush=True)
    det = load_detector()
    dump(detector_test(net, det, names, frames, boxes, xy, flags), res / "detector.json")
    dump(eye_state(net, det, a.cew), res / "cew.json")

    x = ims[:1]
    for _ in range(4):
        landmarks(net, x)
    ts = []
    for _ in range(30):
        start = time.perf_counter()
        landmarks(net, x)
        ts.append((time.perf_counter() - start) * 1e3)
    onnx = load(res / "onnx.json")
    dump({**onnx, "cpu_crop_median_ms": np.median(ts), "cpu_threads": 2}, res / "onnx.json")


if __name__ == "__main__":
    main()
