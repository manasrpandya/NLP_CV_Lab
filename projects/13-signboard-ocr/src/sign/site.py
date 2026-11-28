from pathlib import Path

import cv2 as cv

from .data import samples

examples = {
    "en": {
        "img_10.jpg": ("walkway", (0, 0, 420, 265)),
        "img_67.jpg": ("market", (571, 84, 860, 301)),
    },
    "hi": {
        "b80cd7d1-a0bb-54c8-8d44-0a2468a6625e": ("park", (95, 114, 457, 363)),
        "c0154f64-7bda-5b86-866d-5d7f5a36cd26": ("seating", (45, 178, 516, 316)),
    },
}


def main():
    root = Path("../../web/public/signboard-ocr")
    root.mkdir(parents=True, exist_ok=True)
    for lang, entries in examples.items():
        remaining = entries.copy()
        for sample in samples(lang):
            if sample.name in remaining:
                name, (l, t, r, b) = remaining.pop(sample.name)
                cv.imwrite(str(root / f"{name}.jpg"), sample.im[t:b, l:r], [cv.IMWRITE_JPEG_QUALITY, 92])
            if not remaining:
                break


if __name__ == "__main__":
    main()
