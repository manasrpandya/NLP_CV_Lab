import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from labcore import load

from lmk.data import here, root
from lmk.metrics import eyes

res = here / "results"
figs = here / "report" / "figs"
colors = {"ours": "#197c70", "pipnet": "#bb602e", "mean_shape": "#5a6374"}
labels = {"ours": "Heatmap network", "pipnet": "PIPNet reference", "mean_shape": "Mean shape"}


def finish(f, name):
    figs.mkdir(parents=True, exist_ok=True)
    f.savefig(figs / f"{name}.pdf", bbox_inches="tight")
    plt.close(f)


def ced(err, flags):
    f, axs = plt.subplots(1, 2, figsize=(8.5, 3.25), layout="constrained")
    x = np.linspace(0, 0.20, 241)
    for ax, mask, name in zip(
        axs, [np.ones(len(flags), bool), flags[:, 0]], ["Full test", "Large pose"], strict=True
    ):
        for method, v in err.items():
            v = np.sort(v[mask].mean(axis=-1))
            y = np.searchsorted(v, x, side="right") / len(v)
            ax.plot(100 * x, 100 * y, lw=2, c=colors[method], label=labels[method])
        ax.axvline(10, color="#7a7a7a", lw=1, ls="--")
        ax.set(
            xlabel="Normalised error (%)",
            ylabel="Faces at or below error (%)",
            title=f"{name} ({mask.sum():,})",
            xlim=(0, 20),
            ylim=(0, 100),
        )
        ax.grid(alpha=0.25)
    axs[0].legend(loc="lower right", frameon=False, fontsize=8)
    finish(f, "ced")


def point_map(xy, err):
    groups = [(0, 33), (33, 51), (51, 60), (60, 76), (76, 96), (96, 98)]
    titles = ["Jaw", "Brows", "Nose", "Eyelids", "Mouth", "Pupils"]
    shape = xy.mean(0)
    f, (ax, bar) = plt.subplots(
        1, 2, figsize=(8.5, 3.8), gridspec_kw={"width_ratios": [1.35, 1]}, layout="constrained"
    )
    for i, j in groups:
        if i < 96:
            ax.plot(*shape[i:j].T, color="#bbbbbb", lw=0.8, zorder=0)
    im = ax.scatter(*shape.T, c=err.mean(0) * 100, s=25, cmap="magma_r", edgecolors="white", linewidths=0.25)
    ax.set(aspect="equal", title="Error at each landmark")
    ax.invert_yaxis()
    ax.axis("off")
    f.colorbar(im, ax=ax, shrink=0.80, label="Mean point error (%)")
    vals = [100 * err[:, i:j].mean() for i, j in groups]
    bar.barh(titles[::-1], vals[::-1], color=colors["ours"])
    bar.bar_label(bar.containers[0], fmt="%.1f", padding=4)
    bar.set(xlabel="Mean point error (%)", title="Error by region", xlim=(0, max(vals) * 1.27))
    bar.grid(axis="x", alpha=0.25)
    bar.set_axisbelow(True)
    finish(f, "error-map")


def examples(ims, xy, pred, err, flags):
    values = err.mean(-1)
    order = np.argsort(values)
    ids = np.r_[order[len(order) // 2], order[-3:][::-1]]
    f, axs = plt.subplots(1, len(ids), figsize=(8.5, 2.8), layout="constrained")
    names = ["Pose", "Expression", "Lighting", "Makeup", "Occlusion", "Blur"]
    for panel, (ax, k) in enumerate(zip(axs, ids, strict=True)):
        ax.imshow(ims[k], extent=(0, 1, 1, 0))
        ax.scatter(*xy[k].T, marker="+", c="#ffffff", s=10, linewidths=0.6, label="Label")
        ax.scatter(*pred[k].T, marker="o", c="#46ecc1", s=6, linewidths=0, label="Prediction")
        for eye in eyes:
            p = pred[k, np.r_[eye, eye[0]]]
            ax.plot(*p.T, c="#46ecc1", lw=0.6)
        ax.set(xlim=(0, 1), ylim=(1, 0))
        ax.axis("off")
        case = "Median" if panel == 0 else f"Worst {panel}"
        tags = ", ".join(np.array(names)[flags[k]][:2]) or "No attribute tag"
        ax.set_title(f"{case}  |  {values[k]:.1%}\n{tags}", fontsize=8)
    handles, legend = axs[0].get_legend_handles_labels()
    f.legend(handles, legend, ncol=2, frameon=False, loc="outside lower center", fontsize=8)
    finish(f, "cases")


def train_and_cew():
    train = load(res / "train.json")["rows"]
    cew = load(res / "cew-scores.json")
    threshold = load(res / "cew.json")["threshold"]
    f, (val, hist) = plt.subplots(1, 2, figsize=(8.5, 3.15), layout="constrained")
    val.plot([r["epoch"] for r in train], [100 * r["nme"] for r in train], color=colors["ours"], lw=2)
    best = min(train, key=lambda r: r["nme"])
    val.scatter([best["epoch"]], [100 * best["nme"]], c=colors["ours"], zorder=3, label="Selected epoch")
    val.legend(frameon=False, fontsize=8)
    val.set(xlabel="Epoch", ylabel="Validation NME (%)", title="Checkpoint selection")
    for closed, color in [(True, colors["pipnet"]), (False, colors["ours"])]:
        vals = [r["ear"] for r in cew if r["closed"] == closed and not r["cal"] and r["ear"] is not None]
        hist.hist(
            vals,
            bins=np.linspace(0, 0.5, 21),
            histtype="step",
            lw=2,
            color=color,
            label="Closed" if closed else "Open",
        )
    hist.axvline(threshold, color="#7a7a7a", ls="--", label=f"Threshold {threshold:.3f}")
    hist.legend(frameon=False, fontsize=8)
    hist.set(xlabel="Predicted bilateral eye ratio", ylabel="Faces", title="CEW held-out split")
    for ax in (val, hist):
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    finish(f, "train-cew")


def main():
    with np.load(root / "test.npz") as b:
        ims, xy, flags = b["ims"], b["xy"], b["flags"]
    with np.load(here / "runs" / "predictions.npz") as b:
        pred = b["ours"]
        err = {name: b[f"err_{name}"] for name in labels}
    ced(err, flags)
    point_map(xy, err["ours"])
    examples(ims, xy, pred, err["ours"], flags)
    train_and_cew()


if __name__ == "__main__":
    main()
