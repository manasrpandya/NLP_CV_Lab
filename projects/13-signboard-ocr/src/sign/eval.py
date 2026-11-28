import argparse
import itertools
import json
import math
import platform
import subprocess
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import cv2 as cv

from .assets import tessdata
from .data import samples
from .metrics import errors, match
from .ocr import Paddle, Tesseract, crop


def measure_read(model, sample, pred, det, oracle=None):
    valid, keep, pairs = match(sample.words, pred)
    _, raw_keep, raw_pairs = match(sample.words, det)
    if oracle is None:
        oracle = measure_crops(model, sample, valid)
    exact = sum(errors(sample.words[i].text, pred[j].text)[0] for i, j in pairs.items())
    return dict(
        n=len(valid),
        keep=len(keep),
        matched=len(pairs),
        raw_keep=len(raw_keep),
        raw_matched=len(raw_pairs),
        exact=exact,
        oracle=oracle,
        pairs=pairs,
        pred=[dict(quad=p.quad.tolist(), text=p.text) for p in pred],
    )


def measure_crops(model, sample, valid):
    out = []
    for i in valid:
        gt = sample.words[i]
        crop_gray = cv.cvtColor(crop(sample.im, gt.quad), cv.COLOR_BGR2GRAY)
        sharp = cv.Laplacian(cv.resize(crop_gray, (96, 32)), cv.CV_64F).var()
        dx, dy = gt.quad[1] - gt.quad[0]
        angle = abs(math.degrees(math.atan2(dy, dx)))
        text = model.oracle(sample.im, gt.quad)
        correct, edits, chars = errors(gt.text, text)
        out.append(dict(i=i, text=text, correct=correct, edits=edits, chars=chars, sharp=sharp, angle=angle))
    return out


def divide(a, b):
    return a / b if b else 0.0


def aggregate(rows):
    n, p, hit, rp, rh, ok = (
        sum(row[k] for row in rows) for k in ("n", "keep", "matched", "raw_keep", "raw_matched", "exact")
    )
    oracle = [word for row in rows for word in row["oracle"]]
    ms = [row["ms"] for row in rows]
    return dict(
        images=len(rows),
        words=n,
        precision=divide(hit, p),
        recall=divide(hit, n),
        hmean=divide(2 * hit, p + n),
        raw_hmean=divide(2 * rh, rp + n),
        word_acc=divide(sum(x["correct"] for x in oracle), len(oracle)),
        cer=divide(sum(x["edits"] for x in oracle), sum(x["chars"] for x in oracle)),
        e2e=divide(ok, n),
        ms=median(ms),
        p90_ms=quantiles(ms, n=10, method="inclusive")[8] if len(ms) > 1 else ms[0],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--en-limit", type=int, default=500)
    parser.add_argument("--sparse-only", action="store_true", help="add psm 11 to an existing run")
    args = parser.parse_args()
    if args.en_limit < 1:
        parser.error("--en-limit must be positive")
    root = Path("results")
    root.mkdir(exist_ok=True)
    config = dict(
        cpu=platform.processor(),
        tesseract=subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0],
    )
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        config["cpu"] = next(
            (
                x.split(":", 1)[1].strip()
                for x in cpuinfo.read_text().splitlines()
                if x.startswith("model name")
            ),
            config["cpu"],
        )
    metrics_path = root / "ocr.json"
    metrics = json.loads(metrics_path.read_text()) if args.sparse_only else {"config": config}
    root_tess = tessdata()
    for lang in ("hi", "en"):
        pred_path = root / f"predictions-{lang}.json"
        evaluated = json.loads(pred_path.read_text()) if args.sparse_only else {}
        models = {"sparse": Tesseract(lang, root_tess, psm=11)}
        if not args.sparse_only:
            models = {"paddle": Paddle(lang), "tesseract": Tesseract(lang, root_tess), **models}
        for name in models:
            evaluated[name] = []
        split = samples(lang)
        if args.sparse_only:
            split = itertools.islice(split, len(evaluated["tesseract"]))
        elif lang == "en":
            split = itertools.islice(split, args.en_limit)
        for idx, sample in enumerate(split):
            for name, model in models.items():
                if idx == 0:
                    model.read(sample.im)
                start = perf_counter()
                pred, det = model.read(sample.im)
                ms = (perf_counter() - start) * 1000
                oracle = None
                if name == "sparse":
                    baseline = evaluated["tesseract"][idx]
                    if baseline["image"] != sample.name:
                        raise ValueError("baseline image order differs")
                    oracle = baseline["oracle"]
                row = measure_read(model, sample, pred, det, oracle)
                evaluated[name].append(dict(image=sample.name, ms=ms, **row))
            if idx % 25 == 0:
                print(lang, idx + 1, flush=True)
        metrics[lang] = {name: aggregate(rows) for name, rows in evaluated.items()}
        pred_path.write_text(json.dumps(evaluated, ensure_ascii=False) + "\n")
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
        print(lang, metrics[lang], flush=True)


if __name__ == "__main__":
    main()
