from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from har.tables import heads, load_metrics, names  # noqa: E402

out = Path("report/figs")
col = {
    "vote": "#756b60",
    "mean": "#278183",
    "gru": "#6353a3",
    "transformer": "#a45426",
    "clip": "#315d9c",
}
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": "#e6e3df",
        "grid.linewidth": 0.8,
        "legend.frameon": False,
    }
)


def save(fig, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def errors(res):
    labels = [name.replace("_", " ").capitalize() for name in res["labels"]]
    methods = res["methods"]
    best = res["best"]
    fig, (ax, cm) = plt.subplots(1, 2, figsize=(7.4, 3.5), width_ratios=[1, 1.35])
    ypos = np.arange(len(labels))
    for offset, k in enumerate(heads, start=-1):
        ax.barh(ypos + offset * 0.23, methods[k]["per_class"], height=0.22, color=col[k])
    ax.set_yticks(ypos, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x")
    ax.set_xlabel("Per-class top-1")
    ax.set_title("Trained clip heads", loc="left")

    counts = np.array(methods[best]["confusion"])
    frac = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    cm.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    cm.set_xticks(ypos, labels, rotation=45, ha="right", rotation_mode="anchor")
    cm.set_yticks(ypos, labels)
    cm.set_xlabel("Predicted action")
    cm.set_title(f"{names[best]} confusion", loc="left")
    for i, row in enumerate(frac):
        for j, v in enumerate(row):
            if counts[i, j]:
                cm.text(
                    j,
                    i,
                    f"{100 * v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v >= 0.55 else "#172737",
                )

    fig.legend(ax.containers, [names[k] for k in heads], ncol=3, loc="upper center")
    fig.subplots_adjust(top=0.84, wspace=0.55)
    save(fig, "errors")


def frames(res):
    sweep = res["frame_sweep"]
    fig, ax = plt.subplots(figsize=(5.5, 2.65))
    ns = sorted({int(n) for vals in sweep.values() for n in vals})
    for key, marker in zip(("vote", *heads, "clip"), ("o", "s", "^", "D", "x"), strict=True):
        vals = sweep.get(key, {})
        points = [(n, vals[str(n)]["top1"]) for n in ns if str(n) in vals]
        if points:
            x, y = zip(*points)
            ax.plot(
                x,
                y,
                marker=marker,
                color=col[key],
                label=names[key],
                linestyle="--" if key == "clip" else "-",
            )
    ax.set_xticks(ns)
    ax.set_xlabel("Sampled frames per clip")
    ax.set_ylabel("Test top-1")
    ax.set_ylim(top=1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=3, fontsize=8)
    save(fig, "frames")


def main():
    out.mkdir(parents=True, exist_ok=True)
    res = load_metrics()
    errors(res)
    frames(res)


if __name__ == "__main__":
    main()
