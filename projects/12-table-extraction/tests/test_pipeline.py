from PIL import Image, ImageDraw
from tab.classic import detect
from tab.geometry import Cell, Region, grid, iou
from tab.metrics import average_precision, read_table, teds, text_counts


def test_detection_ap_penalizes_duplicates_and_unfound_tables():
    box = (0, 0, 20, 10)
    gt = {"a": [box], "b": [box], "c": []}
    pred = {"a": [Region(box, "table", 0.9), Region(box, "table", 0.8)], "c": [Region(box, "table", 1.0)]}
    assert abs(average_precision(gt, pred, 0.5) - 0.5 * 51 / 101) < 1e-10


def test_classic_finds_ruled_table():
    im = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(im)
    for y in (50, 95, 140, 185):
        draw.line((60, y, 320, y), fill="black", width=2)
    for x in (60, 160, 320):
        draw.line((x, 50, x, 185), fill="black", width=2)
    boxes = detect(im)
    assert len(boxes) == 1
    assert iou(boxes[0].box, (60, 50, 320, 185)) > 0.95


def test_spanning_cell_roundtrip():
    rr = [
        Region((0, 0, 20, 10), "table row"),
        Region((0, 10, 20, 20), "table row"),
        Region((0, 0, 10, 20), "table column"),
        Region((10, 0, 20, 20), "table column"),
        Region((0, 0, 20, 10), "table spanning cell"),
    ]
    truth = read_table('<tr><td colspan="2">title</td></tr><tr><td>a</td><td>b</td></tr>')
    merged = grid(rr)
    assert merged[0] == Cell(0, 0, 1, 2, (0, 0, 20, 10))
    assert teds(truth, merged) == 1
    assert teds(truth, grid(rr, merge=False)) < 1


def test_rowspan_and_exact_content():
    truth = read_table('<tr><td rowspan="2">a&nbsp;b</td><td></td></tr><tr><td>7.0</td></tr>')
    assert [(c.row, c.col, c.text) for c in truth] == [(0, 0, "a b"), (0, 1, ""), (1, 1, "7.0")]
    assert text_counts(truth, [Cell(0, 0, 2, 1, text="a b"), Cell(1, 0, text="7.0")]) == {
        "nonempty": 2,
        "aligned": 1,
        "correct": 1,
    }


def test_cell_rule_removal_preserves_interior_strokes():
    from tab.ocr import clear_rules

    crop = Image.new("L", (60, 30), "white")
    draw = ImageDraw.Draw(crop)
    draw.line((1, 0, 1, 29), fill=0)
    draw.line((0, 28, 59, 28), fill=0)
    draw.line((24, 8, 24, 21), fill=0)
    cleaned = clear_rules(crop)
    assert cleaned.getpixel((1, 10)) == 255
    assert cleaned.getpixel((24, 28)) == 255
    assert cleaned.getpixel((24, 14)) == 0
