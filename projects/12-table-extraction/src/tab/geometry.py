from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Region:
    box: tuple[float, float, float, float]
    label: str
    score: float = 1.0


@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    rows: int = 1
    cols: int = 1
    box: tuple[float, float, float, float] | None = None
    text: str = ""


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def iou(a, b):
    overlap = area(intersection(a, b))
    union = area(a) + area(b) - overlap
    return overlap / union if union else 0.0


def suppress(regions, threshold):
    keep = []
    for region in sorted(regions, key=lambda r: -r.score):
        if area(region.box) and all(iou(region.box, other.box) <= threshold for other in keep):
            keep.append(region)
    return keep


def grid(regions, merge=True):
    rows = suppress([x for x in regions if x.label == "table row"], 0.45)
    cols = suppress([x for x in regions if x.label == "table column"], 0.45)
    rows.sort(key=lambda r: r.box[1] + r.box[3])
    cols.sort(key=lambda c: c.box[0] + c.box[2])
    boxes = {
        (i, j): intersection(r.box, c.box) for (i, r), (j, c) in product(enumerate(rows), enumerate(cols))
    }
    spans = sorted(
        [r for r in regions if r.label in ("table spanning cell", "table projected row header")],
        key=lambda r: -r.score,
    )
    cells, used = [], set()
    for span in spans if merge else []:
        hits = [
            (i, j)
            for (i, j), box in boxes.items()
            if area(box) and area(intersection(span.box, box)) >= 0.5 * area(box)
        ]
        if len(hits) < 2:
            continue
        i, j = min(r for r, _ in hits), min(c for _, c in hits)
        nr, nc = max(r for r, _ in hits) - i + 1, max(c for _, c in hits) - j + 1
        slots = set(product(range(i, i + nr), range(j, j + nc)))
        if len(hits) != len(slots) or slots & used:
            continue
        used.update(slots)
        bounds = [boxes[pos] for pos in slots]
        box = (
            min(b[0] for b in bounds),
            min(b[1] for b in bounds),
            max(b[2] for b in bounds),
            max(b[3] for b in bounds),
        )
        cells.append(Cell(i, j, nr, nc, box))
    cells.extend(Cell(i, j, box=box) for (i, j), box in boxes.items() if (i, j) not in used)
    return sorted(cells, key=lambda c: (c.row, c.col))
