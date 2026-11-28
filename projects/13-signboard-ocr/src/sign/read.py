import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .assets import tessdata
from .data import decode
from .ocr import Paddle, Tesseract, reading_order
from .translate import Opus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photo", type=Path)
    parser.add_argument("--lang", choices=("en", "hi"), required=True)
    parser.add_argument("--reader", choices=("paddle", "tesseract", "sparse"), default="paddle")
    parser.add_argument("--translate", action="store_true")
    parser.add_argument("--overlay", type=Path)
    args = parser.parse_args()
    im = decode(args.photo.read_bytes())
    if args.reader == "paddle":
        model = Paddle(args.lang)
    else:
        model = Tesseract(args.lang, tessdata(), psm=11 if args.reader == "sparse" else 3)
    words, _ = model.read(im)
    lines = [" ".join(r.text for r in line) for line in reading_order([r for r in words if r.text])]
    result = {"words": [{"text": word.text, "quad": word.quad.tolist()} for word in words], "lines": lines}
    if args.translate:
        mt = Opus(args.lang)
        result["translation"] = [mt(line) for line in lines]
    if args.overlay:
        for word in words:
            cv.polylines(im, [np.rint(word.quad).astype(np.int32)], True, (35, 192, 250), 2, cv.LINE_AA)
        if not cv.imwrite(str(args.overlay), im):
            parser.error(f"could not write {args.overlay}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
