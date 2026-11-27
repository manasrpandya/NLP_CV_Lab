import cv2
import numpy as np

from .geometry import Region, suppress


def detect(im):
    w, h = im.size
    scale = min(1.0, 1000 / max(w, h))
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    gray = cv2.resize(np.asarray(im.convert("L")), (sw, sh), interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(gray, 185, 255, cv2.THRESH_BINARY_INV)
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(3, sw // 18) | 1), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(3, sh // 26) | 1, 1), np.uint8))
    mask = cv2.dilate(horizontal | vertical, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 0.12 * sw or bh < 0.022 * sh:
            continue
        a = horizontal[y : y + bh, x : x + bw]
        b = vertical[y : y + bh, x : x + bw]
        if (a > 0).sum() < 1.7 * bw or (b > 0).sum() < 1.7 * bh:
            continue
        intersections = min(1.0, int(np.count_nonzero(a & b)) / 36)
        box = (x * w / sw, y * h / sh, (x + bw) * w / sw, (y + bh) * h / sh)
        found.append(Region(box, "table", 0.6 + 0.4 * intersections))
    return suppress(found, 0.45)
