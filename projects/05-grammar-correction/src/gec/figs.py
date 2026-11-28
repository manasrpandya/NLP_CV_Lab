from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from labcore import load

out = Path("report/figs")
palette = ["#a1a1aa", "#71717a", "#315a83", "#5375a0", "#157365"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def train_plot():
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.6))
    for panel, (task, name) in zip(ax, [("detect", "ELECTRA-small"), ("correct", "T5-small")], strict=True):
        hist = load(f"results/train_{task}.json")["epochs"]
        epochs = [r["epoch"] for r in hist]
        for k, label, color in [
            ("train_loss", "Training", palette[2]),
            ("val_loss", "Validation", palette[4]),
        ]:
            panel.plot(epochs, [r[k] for r in hist], "o-", label=label, color=color)
        panel.set(title=name, xlabel="Epoch", ylabel="Cross-entropy", xticks=epochs)
    ax[0].legend(frameon=False)
    save(fig, "training")


def correction_plot(m):
    fig, axs = plt.subplots(1, 2, figsize=(8, 2.8))
    cuts = m["gate"]["sweep"]
    for metric, label, color in [
        ("p", "Precision", palette[4]),
        ("r", "Recall", palette[2]),
        ("f05", r"$F_{0.5}$", palette[1]),
    ]:
        axs[0].plot([r["threshold"] for r in cuts], [100 * r[metric] for r in cuts], label=label, color=color)
    axs[0].axvline(m["gate"]["threshold"], color="#555555", linestyle="--", linewidth=0.8)
    axs[0].legend(frameon=False)
    axs[0].set(
        title="Held-out training sentences", xlabel="Gate threshold", ylabel="Score (%)", ylim=(0, 100)
    )
    methods = m["methods"]
    labs = ["Copy input", "SymSpell + Rules", "Pretrained T5", "Fine-tuned T5", "Fine-tuned T5 + Gate"]
    pos = list(range(len(methods)))
    axs[1].barh(pos, [100 * z["gleu"]["mean"] for z in methods.values()], color=palette)
    axs[1].set(title="JFLEG test", xlabel="GLEU", yticks=[], ylim=(-0.7, len(pos) - 0.3), xlim=(0, 92))
    for i, (k, r) in enumerate(methods.items()):
        axs[1].text(1, i, labs[i], va="center", color="black" if k == "copy" else "white", fontsize=8)
        axs[1].text(100 * r["gleu"]["mean"] + 1, i, f"{100 * r['gleu']['mean']:.1f}", va="center", fontsize=8)
    save(fig, "correction")


def main():
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.right": False, "axes.spines.top": False, "font.size": 9})
    train_plot()
    correction_plot(load("results/metrics.json"))


if __name__ == "__main__":
    main()
