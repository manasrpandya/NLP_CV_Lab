import io
import os
import subprocess
from dataclasses import replace

import numpy as np
from PIL import Image, ImageOps

from .geometry import area


def normalize(text):
    import unicodedata

    return " ".join(unicodedata.normalize("NFKC", text).split())


def clear_rules(crop):
    px = np.array(crop)
    ink = px <= 185
    hh, ww = ink.shape
    ys, xs = np.arange(hh), np.arange(ww)
    rows = (ink.sum(1) >= 0.8 * ww) & (np.minimum(ys, hh - ys - 1) < 0.12 * hh)
    cols = (ink.sum(0) >= 0.8 * hh) & (np.minimum(xs, ww - xs - 1) < 0.12 * ww)
    px[rows, :] = 255
    px[:, cols] = 255
    return Image.fromarray(px)


def recognize(im, cell, tessdata=None):
    if not area(cell.box):
        return cell
    box = tuple(round(v) for v in cell.box)
    crop = im.crop(box).convert("L")
    if not min(crop.size):
        return cell
    crop = clear_rules(crop)
    crop = ImageOps.expand(
        crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.BICUBIC), 8, fill=255
    )
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    cmd = ["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "6"]
    if tessdata:
        cmd += ["--tessdata-dir", str(tessdata)]
    result = subprocess.run(
        cmd,
        input=buf.getvalue(),
        capture_output=True,
        check=True,
        timeout=30,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    return replace(cell, text=normalize(result.stdout.decode()))
