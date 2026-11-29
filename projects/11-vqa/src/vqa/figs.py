import argparse
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import torch
from labcore import dev, load, seed_all
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .clip import Encoder, grad_cam, occlusion  # noqa: E402
from .data import fetch, open_image, read_split, seed  # noqa: E402
from .evaluate import load_head  # noqa: E402
from .metrics import vqa_score  # noqa: E402
from .quantized import OnnxEncoder  # noqa: E402
from .tables import answers_for, keys, names, types  # noqa: E402

colors = ("#747779", "#147773", "#536fab", "#9c4d2d", "#8973a4")
cases = ("00015", "00036", "00042", "00145")


def grouped(data, labels, file, ylabel):
    fig, ax = plt.subplots(figsize=(7.3, 2.85), layout="constrained")
    xs = np.arange(len(labels))
    w = 0.15
    for i, (k, c) in enumerate(zip(keys, colors, strict=True)):
        ax.bar(xs + (i - 2) * w, data[k], w, label=names[k], color=c)
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncols=5, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.savefig(file)
    plt.close(fig)


def gallery(root, run, out):
    rows = read_split(root, "vizwiz")
    idx = {r["id"][-5:]: i for i, r in enumerate(rows)}
    predictions = {k: answers_for(run, k, "vizwiz", rows) for k in keys}
    fig, axes = plt.subplots(1, len(cases), figsize=(8.6, 3.5))
    for ax, case in zip(axes, cases, strict=True):
        i = idx[case]
        r = rows[i]
        ax.imshow(open_image(root, r))
        ax.set_axis_off()
        a, n = Counter(r["answers"]).most_common(1)[0]
        note = [textwrap.fill(r["question"], 26), "", textwrap.fill(f"Votes: {a} ({n}/10)", 26)]
        for k in ("clip", "blip", "smol"):
            p = predictions[k][i]
            label = "CLIP" if k == "clip" else names[k]
            score = vqa_score(p, r["answers"])
            note.append(textwrap.fill(f"{label}: {p} [{score:.1f}]", 27))
        ax.text(0.5, -0.07, "\n".join(note), transform=ax.transAxes, ha="center", va="top", fontsize=7)
        ax.set_title(f"VizWiz {case}", fontsize=8, pad=4)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.39, wspace=0.14)
    fig.savefig(out)
    plt.close(fig)


def maps(root, run, out, browser):
    torch.set_num_threads(4)
    seed_all(seed)
    device = "cpu" if browser else dev()
    enc = OnnxEncoder() if browser else Encoder(device)
    head, labels = load_head(browser or run, device)
    fp32_enc = Encoder(device) if browser else enc
    fp32_head, fp32_labels = load_head(run, device)
    fig, ax = plt.subplots(2, 4, figsize=(8.6, 4.35), layout="constrained")
    base = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data"
    examples = [
        ("chelsea", "What animal is pictured?", "What color are its eyes?"),
        ("coffee", "What is in the cup?", "Is there a spoon?"),
    ]
    for axes, (name, *qs) in zip(ax, examples, strict=True):
        path = fetch(f"{base}/{name}.png", root / "figures" / f"{name}.png")
        with Image.open(path) as original:
            im = original.convert("RGB")
        w, h = im.size
        s = min(w, h)
        x, y = (w - s) // 2, (h - s) // 2
        crop = im.crop((x, y, x + s, y + s))
        axes[0].imshow(crop, extent=(0, 1, 1, 0))
        axes[0].set_title("CLIP centre crop", fontsize=9)
        idx, cam = grad_cam(fp32_enc, fp32_head, im, qs[0])
        panels = [(f"Grad-CAM: {fp32_labels[idx]}", cam)]
        for q in qs:
            idx, grid = occlusion(enc, head, im, q)
            panels.append((f"{q}\nOcclusion: {labels[idx]}", grid))
        for a, (label, grid) in zip(axes[1:], panels, strict=True):
            a.imshow(crop, extent=(0, 1, 1, 0))
            hi = grid.max()
            rgba = np.zeros((*grid.shape, 4))
            rgba[..., :3] = [1, 0.32, 0.03]
            if hi > 1e-6:
                rgba[..., 3] = 0.7 * grid / hi
            a.imshow(rgba, extent=(0, 1, 1, 0), interpolation="nearest")
            a.set_title(label, fontsize=8)
        for a in axes:
            a.set_axis_off()
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--run", type=Path, default=Path("runs"))
    p.add_argument("--results", type=Path, default=Path("results/summary.json"))
    p.add_argument("--out", type=Path, default=Path("report/figs"))
    p.add_argument("--browser", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    r = load(args.results)
    grouped(
        {k: [r[k]["test"][t]["acc"] for t in types] for k in keys},
        ["Overall", "Yes/no", "Number", "Other"],
        args.out / "types.pdf",
        "VQA accuracy",
    )
    grouped(
        {
            k: [
                r[k]["test"]["overall"]["acc"],
                r[k]["vizwiz"]["overall"]["acc"],
                r[k]["rephrased"]["all_correct"],
            ]
            for k in keys
        },
        ["VQAv2", "VizWiz", "All four correct"],
        args.out / "robustness.pdf",
        "Score",
    )
    gallery(args.data, args.run, args.out / "failures.pdf")
    maps(args.data, args.run, args.out / "occlusion.pdf", args.browser)


if __name__ == "__main__":
    main()
