import argparse
import math
from dataclasses import asdict
from pathlib import Path

from labcore import dump
from PIL import Image, ImageOps

from .classic import detect
from .geometry import grid
from .model import Transformer
from .ocr import recognize


def extract(im, method, data):
    detector = Transformer("detection", root=data / "models") if method == "transformer" else None
    found = detector(im, 0.65) if detector else detect(im)
    if not found:
        return []
    structure = Transformer("structure", root=data / "models")
    tessdata = data / "tessdata"
    tables = []
    for region in sorted(found, key=lambda r: (r.box[1], r.box[0])):
        x, y, x2, y2 = region.box
        pad = max(12, math.ceil(0.024 * max(im.size)))
        box = (
            max(0, int(x) - pad),
            max(0, int(y) - pad),
            min(im.width, math.ceil(x2) + pad),
            min(im.height, math.ceil(y2) + pad),
        )
        crop = im.crop(box)
        rotated = region.label == "table rotated"
        if rotated:
            crop = crop.transpose(Image.Transpose.ROTATE_270)
        cells = [
            asdict(recognize(crop, c, tessdata if tessdata.is_dir() else None))
            for c in grid(structure(crop, 0.5))
        ]
        tables.append({**asdict(region), "crop": box, "rotated": rotated, "cells": cells})
    return tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--method", choices=("transformer", "lines"), default="transformer")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    with Image.open(args.image) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        canvas = Image.new("RGBA", im.size, "white")
        canvas.alpha_composite(im)
        dump(extract(canvas.convert("RGB"), args.method, args.data), args.out)


if __name__ == "__main__":
    main()
