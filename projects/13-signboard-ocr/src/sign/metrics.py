import unicodedata

import cv2 as cv
from rapidfuzz.distance import Levenshtein


def norm(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join(text.split())


def area(quad):
    return cv.contourArea(quad)


def intersection(a, b):
    return max(0.0, cv.intersectConvexConvex(a, b)[0])


def iou(a, b):
    shared = intersection(a, b)
    union = area(a) + area(b) - shared
    return shared / union if union > 0 else 0.0


def match(gt, pred):
    valid = [i for i, g in enumerate(gt) if g.text != "###"]
    ignore = [g.quad for g in gt if g.text == "###"]
    keep = [
        j for j, p in enumerate(pred) if not any(intersection(p.quad, q) > 0.5 * area(p.quad) for q in ignore)
    ]
    candidates = [(iou(gt[i].quad, pred[j].quad), i, j) for i in valid for j in keep]
    pairs, used = {}, set()
    for score, i, j in sorted(candidates, reverse=True):
        if score < 0.5:
            break
        if i not in pairs and j not in used:
            pairs[i] = j
            used.add(j)
    return valid, keep, pairs


def errors(ref, hyp):
    a, b = norm(ref), norm(hyp)
    return int(a == b), Levenshtein.distance(a, b), len(a)
