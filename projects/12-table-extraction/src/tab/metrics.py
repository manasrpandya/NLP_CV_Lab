from html.parser import HTMLParser
from itertools import product

import numpy as np
from apted import APTED
from apted.helpers import Tree

from .geometry import Cell, iou
from .ocr import normalize


def average_precision(truth, predictions, threshold):
    total = sum(map(len, truth.values()))
    ranked = sorted(
        ((p.score, name, p.box) for name, regions in predictions.items() for p in regions),
        key=lambda item: -item[0],
    )
    used = {name: set() for name in truth}
    hits = []
    for _, name, box in ranked:
        match = max(
            ((iou(box, gt), i) for i, gt in enumerate(truth[name]) if i not in used[name]),
            default=(0, -1),
        )
        hits.append(match[0] >= threshold)
        if hits[-1]:
            used[name].add(match[1])
    if not ranked or not total:
        return 0.0
    tp = np.cumsum(hits)
    precision = np.maximum.accumulate((tp / np.arange(1, len(hits) + 1))[::-1])[::-1]
    recall = tp / total
    return float(np.mean([max(precision[recall >= r], default=0.0) for r in np.linspace(0, 1, 101)]))


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.row = -1
        self.col = 0
        self.used = set()
        self.cells = []
        self.pending = None
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row += 1
            self.col = 0
        elif tag in ("td", "th"):
            while (self.row, self.col) in self.used:
                self.col += 1
            attrs = dict(attrs)
            nr, nc = int(attrs.get("rowspan", 1)), int(attrs.get("colspan", 1))
            self.pending = (self.row, self.col, nr, nc)
            self.used.update(product(range(self.row, self.row + nr), range(self.col, self.col + nc)))
            self.col += nc
            self.text = []
        elif tag == "br" and self.pending:
            self.text.append(" ")

    def handle_data(self, data):
        if self.pending:
            self.text.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.pending:
            self.cells.append(Cell(*self.pending, text=normalize("".join(self.text))))
            self.pending = None


def read_table(html):
    parser = TableParser()
    parser.feed(html)
    parser.close()
    return parser.cells


def table_tree(cells):
    rows = [[] for _ in range(max((c.row + c.rows for c in cells), default=0))]
    for cell in sorted(cells, key=lambda c: (c.row, c.col)):
        rows[cell.row].append(Tree(f"td/{cell.rows}/{cell.cols}"))
    return Tree("table", *(Tree("tr", *row) for row in rows)), len(rows) + len(cells)


def teds(truth, prediction):
    a, n = table_tree(truth)
    b, m = table_tree(prediction)
    if not n or not m:
        return float(n == m)
    return max(0.0, 1 - APTED(a, b).compute_edit_distance() / max(n, m))


def text_counts(truth, prediction):
    lookup = {(c.row, c.col, c.rows, c.cols): normalize(c.text) for c in prediction}
    total = aligned = correct = 0
    for c in truth:
        if not c.text:
            continue
        total += 1
        text = lookup.get((c.row, c.col, c.rows, c.cols))
        if text is not None:
            aligned += 1
            correct += text == normalize(c.text)
    return {"nonempty": total, "aligned": aligned, "correct": correct}
