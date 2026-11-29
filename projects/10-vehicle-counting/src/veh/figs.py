import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from labcore import load

from veh.data import classes, img_path
from veh.evaluate import methods
from veh.tables import names

colors = {"motion": "#87662d", "coco": "#4963a3", "tuned": "#147966", "ref": "#252525"}


def finish(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def pr(res, out):
    fig, ax = plt.subplots(2, 2, figsize=(8.2, 5.5), sharex=True, sharey=True, layout="constrained")
    for a, name in zip(ax.flat, classes):
        for key in methods:
            item = res["detectors"][key]["ap"][name]
            curve = item["precision50"]
            a.plot(np.linspace(0, 1, len(curve)), curve, color=colors[key], lw=1.7, label=names[key])
        a.set(title=name.title() + ("*" if name == "truck" else ""), xlim=(0, 1), ylim=(-0.025, 1.025))
        a.grid(alpha=0.25)
    ax[0, 0].legend(fontsize=8, loc="lower left")
    fig.supxlabel("Recall")
    fig.supylabel("Interpolated precision at IoU 0.50")
    finish(fig, out / "pr.pdf")


def crossings(res, out):
    fig, ax = plt.subplots(2, 2, figsize=(8.1, 5.4), sharex=True, layout="constrained")
    for a, (seq, row) in zip(ax.flat, res["sequences"].items()):
        for key in ("ref", *methods):
            events = row["events"][key]
            ts = [0] + [e["t"] for e in events] + [16]
            a.step(
                ts,
                [0] + list(range(1, len(events) + 1)) + [len(events)],
                where="post",
                lw=1.7,
                color=colors[key],
                label=names.get(key, "Ground truth"),
                linestyle="--" if key == "ref" else "-",
            )
        a.set(title=f"MVI {seq} ({row['weather']})", xlim=(0, 16))
        a.grid(alpha=0.25)
    ax[0, 0].legend(fontsize=7, loc="upper left", ncol=2)
    fig.supxlabel("Seconds into the clip")
    fig.supylabel("Cumulative crossings")
    finish(fig, out / "crossings.pdf")


def losses(history, out):
    fig, ax = plt.subplots(figsize=(6.5, 2.3), layout="constrained")
    x = [r["epoch"] for r in history]
    ax.plot(x, [r["loss"] for r in history], "o-", color=colors["tuned"], label="Training (with denoising)")
    ax.plot(x, [r["val_loss"] for r in history], "s-", color=colors["coco"], label="Validation")
    best = min(history, key=lambda row: row["val_loss"])
    ax.axvline(best["epoch"], ls=":", color=colors["ref"], label="Selected")
    ax.set(xticks=x, xlabel="Epoch", ylabel="Mean objective")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    finish(fig, out / "training.pdf")


def failures(res, root, out):
    fig, axs = plt.subplots(1, 2, figsize=(8.7, 3.15), layout="constrained")
    for ax, (label, d) in zip(axs, res["failures"].items()):
        im = cv2.imread(str(img_path(root, d["seq"], d["frame"])))
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), extent=(0, 1, 1, 0), aspect=im.shape[0] / im.shape[1])
        for tr in d["tracks"]:
            x, y, x2, y2 = tr["box"]
            ax.add_patch(patches.Rectangle((x, y), x2 - x, y2 - y, fill=False, color="#5eead4", lw=1))
        misses = sorted(d["misses"], key=lambda obj: -obj["occ"])[:1] if label == "occlusion" else d["misses"]
        for obj in misses:
            x, y, x2, y2 = obj["box"]
            ax.add_patch(patches.Rectangle((x, y), x2 - x, y2 - y, fill=False, color="#ff4c55", lw=1.5))
        ax.set(xlim=(0, 1), ylim=(1, 0), title=f"{label.title()} | MVI {d['seq']}, frame {d['frame']}")
        ax.axis("off")
    finish(fig, out / "failures.pdf")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--out", type=Path, default=Path("report/figs"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = load(args.results / "eval.json")
    pr(res, args.out)
    crossings(res, args.out)
    losses(load(args.results / "train.json"), args.out)
    failures(res, args.root, args.out)
