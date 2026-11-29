import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from .data import root
from .export import write

names = {"zero": "Zero-shot CLIP", "probe": "CLIP + linear probe", "mobile": "MobileNetV3 Small"}
title_names = {"template": "Label template", "title": "Raw GRU", "blip": "BLIP", "guarded": "Filtered GRU"}
out = Path("report/figs")


def plot(metrics):
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    fields = list(metrics["classes"])
    for j, (key, name) in enumerate(names.items()):
        ax.bar(
            [i + j * 0.24 for i in range(len(fields))],
            [100 * metrics["recognition"][key][f]["top1"] for f in fields],
            width=0.22,
            label=name,
            color=("#8497a8", "#075f74", "#d09146")[j],
        )
    ax.set_xticks([i + 0.24 for i in range(len(fields))], [f.capitalize() for f in fields])
    ax.set(ylabel="Test top-1 accuracy (%)", ylim=(0, 110))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncols=3, loc="upper center", frameon=False)
    fig.savefig(out / "recognition.pdf")
    plt.close(fig)


def audit():
    notes = json.loads(Path("results/audit_notes.json").read_text())
    rows = json.loads((root / "audit/samples.json").read_text())
    im = Image.new("RGB", (900, 640), "white")
    draw = ImageDraw.Draw(im)
    for j, row in enumerate(rows):
        x, y = j % 5 * 180 + 24, j // 5 * 160
        with Image.open(root / f"audit/{j:02d}.jpg") as thumb:
            im.paste(thumb.resize((132, 132)), (x, y))
        draw.text((x, y + 134), f"{j + 1:02d}   {row['sku']}", fill="black")
        row["review"] = notes[str(row["sku"])]
    im.save(out / "audit.jpg", quality=90)
    write(rows, Path("results/audit.json"))


def tables(m):
    def table(name, entries):
        rows = "".join(" & ".join(row) + r" \\" + "\n" for row in entries)
        (out / f"{name}.tex").write_text(rows + r"\bottomrule" + "\n")

    def pct(x):
        return f"{100 * x:.1f}"

    table(
        "recognition",
        (
            [names[key], *(f"{pct(v['top1'])} / {pct(v['top5'])}" for v in row.values())]
            for key, row in m["recognition"].items()
        ),
    )
    pools = ("Full training pool", "Browser catalogue")
    table(
        "retrieval",
        (
            [
                name,
                str(row["eligible"]),
                *(pct(row[f"{metric}@{k}"]) for metric in ("recall", "hit") for k in (1, 4, 10)),
            ]
            for name, row in zip(pools, m["retrieval"].values(), strict=True)
        ),
    )
    table(
        "titles",
        (
            [
                title_names[key],
                f"{row['bleu']:.2f}",
                f"{row['cider']:.2f}",
                pct(row["contradiction"]),
                pct(row["attribute_coverage"]),
            ]
            for key, row in m["titles"].items()
        ),
    )


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    m = json.loads(Path("results/metrics.json").read_text())
    plot(m)
    tables(m)
    audit()
