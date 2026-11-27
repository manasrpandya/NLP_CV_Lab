import io
import os
import subprocess
from dataclasses import replace

from PIL import Image, ImageOps

from .geometry import area


def normalize(text):
    import unicodedata

    return " ".join(unicodedata.normalize("NFKC", text).split())


def recognize(im, cell, tessdata=None):
    if not area(cell.box):
        return cell
    box = tuple(round(v) for v in cell.box)
    crop = im.crop(box).convert("L")
    if not min(crop.size):
        return cell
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
