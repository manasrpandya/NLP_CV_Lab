import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def page(title, label, description):
    im = Image.new("RGB", (1000, 960), "#fff")
    draw = ImageDraw.Draw(im)
    draw.text((68, 52), label.upper(), font=font(17, True), fill="#436159")
    draw.text((68, 95), title, font=font(39, True), fill="#192721")
    draw.text((68, 160), description, font=font(19), fill="#323b38")
    draw.line((68, 204, 932, 204), fill="#9baaa3", width=2)
    return im, draw


def table(draw, top, widths, rows, ruled=False, group=None):
    left, row_h = 68, 54
    y = top
    for i, row in enumerate(rows):
        x = left
        heading = i == 0 or (group is not None and i == 1)
        cells = [(row[0], sum(widths))] if group == i else list(zip(row, widths, strict=True))
        for value, w in cells:
            if heading:
                draw.rectangle((x, y, x + w, y + row_h), fill="#e7efec")
            if ruled:
                draw.rectangle((x, y, x + w, y + row_h), outline="#40554d", width=2)
            draw.text((x + 12, y + 15), value, font=font(20, heading), fill="#182621")
            x += w
        y += row_h
    if not ruled:
        draw.line((left, y, left + sum(widths), y), fill="#40554d", width=2)
    return y


def create(out):
    out.mkdir(parents=True, exist_ok=True)
    im, draw = page(
        "Stock sheet", "warehouse / receiving", "Incoming supplies checked against the weekly order."
    )
    end = table(
        draw,
        263,
        [285, 160, 158, 261],
        [
            ("Item", "Ordered", "Received", "Condition"),
            ("Filter cartridge", "24", "24", "Good"),
            ("Sample vial", "60", "58", "Two missing"),
            ("Glove pack", "12", "12", "Good"),
            ("Label roll", "18", "18", "Good"),
            ("Seal strip", "30", "30", "Good"),
        ],
        ruled=True,
    )
    draw.text((68, end + 48), "Receiving log closed at 16:30.", font=font(17), fill="#49534f")
    im.save(out / "stock.png", optimize=True)

    im, draw = page(
        "Field survey", "wetland / monitoring", "Counts were taken along the east bank over four mornings."
    )
    end = table(
        draw,
        263,
        [260, 200, 200, 204],
        [
            ("Site", "Open water", "Reed bed", "Total"),
            ("Footbridge", "12", "8", "20"),
            ("North bend", "16", "13", "29"),
            ("Lower inlet", "7", "11", "18"),
            ("Gravel bar", "14", "5", "19"),
            ("All sites", "49", "37", "86"),
        ],
    )
    draw.text((68, end + 48), "Counts record individual observations.", font=font(17), fill="#49534f")
    im.save(out / "survey.png", optimize=True)

    im, draw = page(
        "Budget summary", "community project / quarter 2", "Estimates for supplies and recurring costs."
    )
    end = table(
        draw,
        246,
        [400, 230, 234],
        [
            ("One-time purchases",),
            ("Item", "Estimate", "Actual"),
            ("Field kit", "820", "790"),
            ("Storage", "360", "350"),
        ],
        ruled=True,
        group=0,
    )
    draw.text((68, end + 29), "Recurring costs are tracked separately.", font=font(17), fill="#49534f")
    table(
        draw,
        end + 82,
        [400, 230, 234],
        [
            ("Category", "Monthly", "Quarter"),
            ("Transport", "140", "420"),
            ("Maintenance", "95", "285"),
            ("Printing", "30", "90"),
        ],
        ruled=True,
    )
    im.save(out / "budget.png", optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    create(parser.parse_args().out)
