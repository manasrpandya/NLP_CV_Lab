import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from mt.tables import names, results, sets  # noqa: E402

colors = ["#617591", "#a35467", "#788c64", "#166466", "#4c4376"]


def save(fig, target):
    fig.savefig(target, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def lengths(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.9), sharey=True)
    for (split, title), ax in zip(sets.items(), axes, strict=True):
        for row, color in zip(res, colors):
            s = row["sets"][split]["by_length"]
            ax.plot(
                [x["words"] for x in s],
                [x["bleu"] for x in s],
                marker="o",
                color=color,
                linewidth=1.45,
                label=names[row["kind"]],
            )
        ax.grid(axis="y", alpha=0.18)
        ax.set(title=title, xlabel="English words")
    axes[0].set_ylabel("Corpus BLEU")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, fontsize=8)
    fig.subplots_adjust(bottom=0.30, wspace=0.16)
    save(fig, out / "length.pdf")


def beams(res, out):
    rows = next(row for row in res if row["kind"] == "tuned")["sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.2))
    for ax, key, label in zip(axes, ["bleu", "ms"], ["Corpus BLEU", "ms per sentence"], strict=True):
        beam = [r["beam"] for r in rows]
        ax.plot(beam, [r[key] for r in rows], marker="o", color=colors[3])
        ax.set(xscale="log", xticks=beam, xticklabels=beam, xlabel="Beam width", ylabel=label)
        ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    save(fig, out / "beam.pdf")


def alignments(res, out):
    models = [row for row in res if row["kind"] in {"gru", "transformer", "tuned"}]
    fig, axes = plt.subplots(1, len(models), figsize=(7.35, 3.5), squeeze=False)
    for row, ax in zip(models, axes[0], strict=True):
        ex = row["examples"][0]
        weights = np.array(ex["weights"])
        ax.imshow(weights, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1, interpolation="none")
        en = [p.replace("▁", "␣") for p in ex["en"]]
        ax.set_xticks(range(len(en)), en, rotation=65, ha="right", fontsize=7)
        ax.set_yticks(range(0, len(ex["hi"]), max(1, len(ex["hi"]) // 10)))
        ax.set(title=names[row["kind"]], xlabel="English pieces")
    axes[0, 0].set_ylabel("Hindi piece index")
    fig.tight_layout()
    save(fig, out / "attention.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("report/figs"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = results(args.results)
    lengths(res, args.out)
    beams(res, args.out)
    alignments(res, args.out)


if __name__ == "__main__":
    main()
