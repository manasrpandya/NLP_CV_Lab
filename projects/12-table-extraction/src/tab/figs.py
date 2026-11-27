from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from labcore import load
from matplotlib.patches import Rectangle
from PIL import Image


def rectangles(ax, boxes, color, line="-", weight=1.1):
    for x1, y1, x2, y2 in boxes:
        if x1 < x2 and y1 < y2:
            ax.add_patch(
                Rectangle(
                    (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linestyle=line, linewidth=weight
                )
            )


def background(ax, path, title):
    with Image.open(path) as im:
        ax.imshow(im.convert("RGB"))
        ax.set_xlim(0, im.width)
        ax.set_ylim(im.height, 0)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def detection(data, out, cases):
    picks = [
        ("PMC5126558_2.jpg", "Ruled and lightly ruled tables"),
        ("PMC4967509_3.jpg", "Tables without vertical ruling"),
        ("PMC3274059_4.jpg", "Low-confidence detections"),
    ]
    fig, axes = plt.subplots(1, len(picks), figsize=(10, 4.9), layout="constrained")
    for ax, (name, title) in zip(axes, picks, strict=True):
        record = cases[name]
        background(ax, data / "pages" / name, f"{title}\n{name.removesuffix('.jpg')}")
        rectangles(ax, record["truth"], "#ae3573", "--")
        rectangles(ax, [r["box"] for r in record["morphology"]], "#d57812")
        rectangles(ax, [r["box"] for r in record["transformer"] if r["score"] >= 0.65], "#067b99")
    fig.savefig(out / "detection.pdf")
    plt.close(fig)


def structure(data, out, records):
    good = "PMC4595315_table_2.jpg"
    bad = min(records, key=lambda name: records[name]["teds_merged"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    for i, name in enumerate((good, bad)):
        path = data / "crops" / name
        result = records[name]
        background(axes[i, 0], path, name.removesuffix(".jpg"))
        background(axes[i, 1], path, f"Predicted cells (TEDS-S {result['teds_merged']:.2f})")
        cells = result["cells"]
        rectangles(
            axes[i, 1], [c["box"] for c in cells if c["rows"] == c["cols"] == 1], "#187456", weight=0.7
        )
        rectangles(axes[i, 1], [c["box"] for c in cells if c["rows"] > 1 or c["cols"] > 1], "#cf7f13")
    fig.savefig(out / "structure.pdf")
    plt.close(fig)


if __name__ == "__main__":
    out = Path("report/figs")
    out.mkdir(parents=True, exist_ok=True)
    detection(Path("data"), out, load("results/detection.json")["examples"])
    structure(Path("data"), out, load("results/structure.json")["examples"])
