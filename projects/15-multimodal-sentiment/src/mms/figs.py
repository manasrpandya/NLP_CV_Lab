import argparse
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from labcore import load

from mms.data import labels
from mms.tables import cap

colors = ("#506584", "#ae674b", "#2c796d")


def save(fig, dest, name):
    fig.savefig(dest / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def confusion(m, dest):
    cm = np.array(m["gate_confusion"])
    frac = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4, 3.7), layout="constrained")
    im = ax.imshow(frac, vmin=0, vmax=1, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j,
            i,
            f"{v}\n{frac[i, j]:.0%}",
            ha="center",
            va="center",
            color="white" if frac[i, j] > 0.58 else "#182439",
        )
    ax.set(
        xticks=range(3),
        xticklabels=[x.title() for x in labels],
        yticks=range(3),
        yticklabels=[x.title() for x in labels],
        xlabel="Predicted class",
        ylabel="Pooled annotation",
    )
    fig.colorbar(im, ax=ax, label="Share of true class")
    save(fig, dest, "confusion")


def gate_hist(m, dest):
    fig, ax = plt.subplots(figsize=(6.8, 2.7), layout="constrained")
    edges = np.linspace(0, 1, 21)
    for c, key in zip(colors, ("agree", "disagree")):
        counts = np.array(m["gate_weight"][key]["hist"])
        ax.stairs(
            counts / counts.sum(),
            edges,
            label=f"Experts {key} ($n={counts.sum()}$)",
            fill=True,
            alpha=0.3,
            color=c,
        )
        ax.stairs(counts / counts.sum(), edges, color=c)
    ax.axvline(0.5, color="#777777", ls="--", lw=0.8)
    ax.set(xlim=(0, 1), xlabel="Caption weight   (0 = photo only, 1 = caption only)", ylabel="Share in bin")
    ax.legend(frameon=False)
    save(fig, dest, "gate")


def subsets(m, dest):
    ks = ["text", "image", "late", "late_tuned", "early", "early_matched", "gate"]
    ms = m["models"]
    y = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=(7.0, 3.5), layout="constrained")
    for c, key, off in zip(colors, ("agree", "disagree"), (-0.18, 0.18)):
        n = ms["gate"][key]["n"]
        vals = [ms[k][key]["macro_f1"] for k in ks]
        bs = ax.barh(y + off, vals, height=0.30, color=c, label=f"{key.title()} ($n={n}$)")
        ax.bar_label(bs, fmt="%.2f", padding=3, fontsize=8)
    ax.set(yticks=y, yticklabels=[cap[k] for k in ks], xlim=(0, 1.04), xlabel="Macro-F1 (three classes)")
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    save(fig, dest, "subsets")


def cases(m, dest, notes):
    by_id = {r["id"]: r for r in m["examples"]}
    fig, axes = plt.subplots(len(notes), 1, squeeze=False, figsize=(7, 1.53 * len(notes)))
    for ax, note in zip(axes.flat, notes):
        r = by_id[note["id"]]
        ax.axis("off")
        titles = (
            f"Post {r['id']}  /  {note['title']}",
            f"Caption {r['text_pred']}  ·  Photo {r['image_pred']}  ·  Combined {r['gate_pred']}",
        )
        ax.text(0.025, 0.88, titles[0], weight="bold", size=10, transform=ax.transAxes)
        ax.text(0.025, 0.64, fill(note["description"], width=103), size=9, va="top", transform=ax.transAxes)
        ax.text(0.025, 0.25, titles[1], size=9, color=colors[0], transform=ax.transAxes)
        footer = f"Annotation {r['y']}  ·  Photo weight {1 - r['text_weight']:.0%}"
        ax.text(0.025, 0.05, footer, size=9, transform=ax.transAxes)
        ax.plot([0, 1], [0, 0], color="#dddddd", lw=1, transform=ax.transAxes)
    fig.subplots_adjust(hspace=0.24, top=0.98, bottom=0.02, left=0, right=1)
    save(fig, dest, "examples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("report/figs"))
    cfg = ap.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    m = load(cfg.results / "metrics.json")
    confusion(m, cfg.out)
    gate_hist(m, cfg.out)
    subsets(m, cfg.out)
    notes = cfg.results / "examples.json"
    if notes.exists():
        cases(m, cfg.out, load(notes))


if __name__ == "__main__":
    main()
