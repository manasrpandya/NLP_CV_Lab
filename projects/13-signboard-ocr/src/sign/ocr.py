import csv
import io
import math
import re
import subprocess
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import onnxruntime as ort

from .assets import labels, ocr_path

cv.setNumThreads(1)
max_side = 960


@dataclass
class Region:
    quad: np.ndarray
    text: str = ""


def session(path):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 2
    cfg.inter_op_num_threads = 1
    cfg.log_severity_level = 3
    return ort.InferenceSession(path, sess_options=cfg, providers=["CPUExecutionProvider"])


def run(mdl, x):
    return mdl.run(None, {mdl.get_inputs()[0].name: x})[0]


def rectangle(l, t, r, b):
    return np.array([[l, t], [r, t], [r, b], [l, b]], dtype=np.float32)


def size(quad):
    return np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[3] - quad[0])


def crop(im, quad):
    w, h = (max(2, round(float(v))) for v in size(quad))
    trans = cv.getPerspectiveTransform(quad.astype("float32"), rectangle(0, 0, w, h))
    patch = cv.warpPerspective(im, trans, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    if h > 1.5 * w:
        patch = cv.rotate(patch, cv.ROTATE_90_COUNTERCLOCKWISE)
    return patch


def components(prob):
    mask = (prob > 0.3).astype(np.uint8)
    _, ids, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    for k, (l, t, w, h, n) in enumerate(stats[1:], 1):
        if n < 9 or min(w, h) < 2:
            continue
        yy, xx = np.where(ids[t : t + h, l : l + w] == k)
        if prob[yy + t, xx + l].mean() < 0.6:
            continue
        x, y = xx - xx.mean(), yy - yy.mean()
        theta = 0.5 * np.arctan2(2 * (x * y).sum(), (x * x - y * y).sum())
        theta = (theta + np.pi / 4) % (np.pi / 2) - np.pi / 4
        c, s = np.cos(theta), np.sin(theta)
        u, v = xx * c + yy * s, -xx * s + yy * c
        a, b = u.max() - u.min() + 1, v.max() - v.min() + 1
        if min(a, b) < 3:
            continue
        pad = 1.5 * a * b / (2 * (a + b))
        quad = rectangle(u.min() - pad, v.min() - pad, u.max() + pad, v.max() + pad)
        yield quad @ np.array([[c, s], [-s, c]], dtype=np.float32) + np.float32([l, t])


def ctc(logits, alphabet):
    if len(alphabet) != logits.shape[-1]:
        raise ValueError(f"alphabet has {len(alphabet)} labels for {logits.shape[-1]} classes")
    ids = logits.argmax(-1)
    return [(str(alphabet[k]), i) for i, k in enumerate(ids) if k and (not i or k != ids[i - 1])]


def subwords(region, events, active_steps):
    text = "".join(ch for ch, _ in events).strip()
    tokens = text.split()
    w, h = size(region.quad)
    if len(tokens) < 2 or h > 1.5 * w:
        return [Region(region.quad, text)]
    cuts = [0.0]
    for i, (ch, step) in enumerate(events[1:-1], 1):
        if ch.isspace() and not events[i - 1][0].isspace() and not events[i + 1][0].isspace():
            cuts.append(min(1.0, (step + 0.5) / active_steps))
    if len(cuts) != len(tokens) or cuts[-1] >= 1:
        cuts = np.linspace(0, 1, len(tokens) + 1)[:-1].tolist()
    cuts.append(1.0)
    a, b, c, d = region.quad
    return [
        Region(np.array([a + l * (b - a), a + r * (b - a), d + r * (c - d), d + l * (c - d)]), tok)
        for tok, l, r in zip(tokens, cuts, cuts[1:], strict=False)
    ]


def reading_order(regions):
    lines = []
    for reg in sorted(regions, key=lambda r: float(r.quad[:, 1].mean())):
        y = float(reg.quad[:, 1].mean())
        h = float(size(reg.quad)[1])
        line = next((line for cy, ch, line in lines if abs(y - cy) < 0.5 * min(h, ch)), None)
        if line is None:
            lines.append((y, h, [reg]))
        else:
            line.append(reg)
    return [sorted(line, key=lambda r: float(r.quad[:, 0].mean())) for _, _, line in lines]


class Paddle:
    def __init__(self, lang):
        self.det = session(ocr_path("det", "inference.onnx"))
        self.rec = session(ocr_path(lang, "inference.onnx"))
        self.alphabet = labels(lang)

    def detect(self, im):
        h, w = im.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        nw, nh = (max(32, round(v * scale / 32) * 32) for v in (w, h))
        im = cv.resize(im, (nw, nh)).astype(np.float32) / 255
        x = (im - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        prob = run(self.det, np.ascontiguousarray(x.transpose(2, 0, 1)[None]))[0, 0]
        fact = np.float32([w / prob.shape[1], h / prob.shape[0]])
        return [Region((q * fact).clip(0, [w, h]).astype(np.float32)) for q in components(prob)]

    def recognise(self, im, quad):
        patch = crop(im, quad)
        w = min(960, math.ceil(48 * patch.shape[1] / patch.shape[0]))
        full = max(320, math.ceil(w / 16) * 16)
        x = np.zeros((1, 3, 48, full), np.float32)
        x[0, :, :, :w] = cv.resize(patch, (w, 48)).transpose(2, 0, 1).astype(np.float32) / 127.5 - 1
        logits = run(self.rec, x)[0]
        return ctc(logits, self.alphabet), max(1, len(logits) * w / full)

    def read(self, im):
        regions = self.detect(im)
        words = [word for r in regions for word in subwords(r, *self.recognise(im, r.quad))]
        return words, regions

    def oracle(self, im, quad):
        events, _ = self.recognise(im, quad)
        return "".join(ch for ch, _ in events)


class Tesseract:
    def __init__(self, lang, root, psm=3):
        self.lang = {"en": "eng", "hi": "hin"}[lang]
        self.root = root
        self.psm = psm

    def infer(self, im, psm, fmt):
        _, png = cv.imencode(".png", im)
        return subprocess.run(
            [
                "tesseract",
                "stdin",
                "stdout",
                "--tessdata-dir",
                str(self.root),
                "-l",
                self.lang,
                "--psm",
                str(psm),
                "-c",
                f"tessedit_create_{fmt}=1",
            ],
            input=png.tobytes(),
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8")

    def read(self, im):
        rows = csv.DictReader(
            io.StringIO(self.infer(im, self.psm, "tsv")), delimiter="\t", quoting=csv.QUOTE_NONE
        )
        words = []
        for row in rows:
            if row["level"] == "5" and row["text"] and row["text"].strip():
                l, t, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
                words.append(Region(rectangle(l, t, l + w, t + h), row["text"].strip()))
        return words, words

    def oracle(self, im, quad):
        patch = crop(im, quad)
        if patch.shape[0] < 36:
            k = 36 / patch.shape[0]
            patch = cv.resize(patch, None, fx=k, fy=k, interpolation=cv.INTER_CUBIC)
        patch = cv.copyMakeBorder(patch, 8, 8, 8, 8, cv.BORDER_CONSTANT, value=(255, 255, 255))
        return re.sub(r"\s+", " ", self.infer(patch, 8, "txt").strip())
