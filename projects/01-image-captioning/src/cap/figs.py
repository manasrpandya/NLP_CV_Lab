import argparse
import json
import math
from pathlib import Path
from textwrap import fill

import matplotlib
import numpy as np
from PIL import Image

from cap.tables import labels, load

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def size_plot(rows, out):
    rows = [r for r in rows if r["mode"] == "greedy" and r["dataset"].startswith("flickr8k")]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 3))
    for r in rows:
        x = r["params"] / 1e6
        ax.scatter(x, r["cider"], color="#dc6a35", zorder=3)
        offset = (5, -12) if r["kind"] == "vitgpt2" else (5, 5)
        ax.annotate(labels[r["kind"]], (x, r["cider"]), xytext=offset, textcoords="offset points")
    ax.set(xlabel="Parameters (millions, log scale)", ylabel="CIDEr", xscale="log")
    ax.margins(x=0.34, y=0.25)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "size.pdf")
    plt.close(fig)


def learning(root, out):
    fig, ax = plt.subplots(figsize=(7, 3))
    seen = False
    for kind in ["cnn", "vit"]:
        path = root / f"train_{kind}.json"
        if not path.exists():
            continue
        seen = True
        rows = json.loads(path.read_text())["epochs"]
        (line,) = ax.plot(
            [r["epoch"] for r in rows],
            [r["val_loss"] for r in rows],
            "o-",
            label=f"{labels[kind]}, validation",
        )
        ax.plot(
            [r["epoch"] for r in rows],
            [r["train_loss"] for r in rows],
            "--",
            color=line.get_color(),
            label=f"{labels[kind]}, training",
        )
    if seen:
        ax.set(xlabel="Epoch", ylabel="Cross-entropy per token")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / "learning.pdf")
    plt.close(fig)


def example_plot(details, data, out):
    rows = json.loads(details.read_text())
    high = max(rows, key=lambda r: r["cider"])
    low = min((r for r in rows if r["caption"] and r["image"] != high["image"]), key=lambda r: r["cider"])
    fig, ax = plt.subplots(2, 2, figsize=(7, 5))
    for r, (left, right), lab in zip([high, low], ax, ["High overlap", "Low overlap"]):
        with Image.open(data / "images" / r["image"]) as im:
            left.imshow(im)
        left.set_title(f"{lab}, CIDEr {r['cider']:.2f}", fontsize=10)
        right.text(0, 0.8, fill("Generated: " + r["caption"], 38), va="top", fontsize=10)
        right.text(0, 0.45, fill("Reference: " + r["refs"][0], 38), va="top", fontsize=10)
        left.axis("off")
        right.axis("off")
    fig.tight_layout()
    fig.savefig(out / "examples.pdf")
    plt.close(fig)
    for r in [high, *rows]:
        if r.get("attention") and len({d["word"] for d in r["attention"]}) >= 4:
            break
    else:
        return
    words = {d["word"]: d["weights"] for d in r["attention"]}
    nontrivial = [(w, v) for w, v in words.items() if w not in {"a", "the", "in", "of", "is", "and"}]
    words = (nontrivial if len(nontrivial) >= 3 else list(words.items()))[:4]
    fig, axs = plt.subplots(1, len(words) + 1, figsize=(7.3, 2.05))
    with Image.open(data / "images" / r["image"]) as im:
        im = im.convert("RGB").resize((224, 224))
    for i, a in enumerate(axs):
        a.imshow(im)
        a.axis("off")
        if i == 0:
            a.set_title("Input", fontsize=10)
        else:
            word, weights = words[i - 1]
            side = math.isqrt(len(weights))
            matrix = np.asarray(weights).reshape(side, side)
            a.imshow(
                matrix,
                extent=(0, 224, 224, 0),
                cmap="magma",
                alpha=0.55,
                vmin=0,
                vmax=max(matrix.max(), 1e-6),
                interpolation="bilinear",
            )
            a.set_title(word, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "attention.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, default=Path("data/flickr8k"))
    p.add_argument("--details", type=Path)
    args = p.parse_args()
    out = Path("report/figs")
    out.mkdir(parents=True, exist_ok=True)
    size_plot(load(args.results), out)
    learning(args.results, out)
    if args.details:
        example_plot(args.details, args.data, out)


if __name__ == "__main__":
    main()
