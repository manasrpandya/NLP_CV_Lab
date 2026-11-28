from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from labcore import load  # noqa: E402

from qa import data  # noqa: E402

out = Path("report/figs")
# one colour per model, same order everywhere
col = {
    "baseline": "#9a958a",
    "distilbert": "#eb6834",
    "tinyroberta": "#2a78d6",
    "roberta-base": "#6250d6",
    "deberta-base": "#1baf7a",
    "roberta-large": "#b0306a",
    "student": "#e8a317",
    "student-hard": "#c9b27a",
}
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e4e2dc",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "legend.frameon": False,
    }
)
short = {
    "distilbert": "DistilBERT",
    "tinyroberta": "TinyRoBERTa",
    "roberta-base": "RoBERTa-base",
    "deberta-base": "DeBERTa-v3-base",
    "roberta-large": "RoBERTa-large",
    "student": "MiniLMv2 + KD (ours)",
    "student-hard": "MiniLMv2, hard labels",
    "baseline": "BM25 sentence",
}


def tradeoff(m, b, o):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    # (model key, latency key, f1, label, label offset in points, alignment)
    pts = [(k, k, m[k]["tuned"]["f1"], short[k], (0, 10), "center") for k in short if k in m and k in b]
    pts = [p for p in pts if p[0] not in ("baseline", "student", "student-hard")]
    pts.append(("student", "student", m["student"]["tuned"]["f1"], "ours, PyTorch", (6, 8), "left"))
    if "onnx-int8" in b and "test_int8" in o:
        pts.append(("student", "onnx-int8", o["test_int8"]["f1"], "ours, int8 ONNX", (0, -15), "center"))
    place = {
        "roberta-large": ((0, -20), "center"),
        "deberta-base": ((0, 13), "center"),
        "roberta-base": ((0, 11), "center"),
        "tinyroberta": ((0, -17), "center"),
        "distilbert": ((10, -3), "left"),
    }
    for k, lat, y, lab, off, ha in pts:
        off, ha = place.get(k, (off, ha))
        hollow = lat == "student"
        ax.scatter(
            b[lat]["ms"],
            y,
            s=max(m[k]["params_m"], 20) * 1.3,
            facecolor="white" if hollow else col[k],
            edgecolor=col[k],
            linewidth=1.4,
            alpha=0.9,
            zorder=3,
        )
        ax.annotate(lab, (b[lat]["ms"], y), xytext=off, textcoords="offset points", fontsize=8, ha=ha)
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 400, 800], ["20", "50", "100", "200", "400", "800"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(15, 950)
    ax.set_ylim(55, 95)
    ax.set_xlabel("CPU latency per question (ms, 4 threads, log scale)")
    ax.set_ylabel("SQuAD 2.0 F1 (held-out half)")
    ax.set_title("Marker area is the parameter count", fontsize=8.5, loc="left")
    fig.savefig(out / "tradeoff.png")
    plt.close(fig)


def hasno(m):
    ks = [k for k in short if k in m and k != "baseline"]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for k in ks:
        sw = [s for s in m[k]["sweep"] if "no_acc" in s and "has_f1" in s]
        ax.plot([s["no_acc"] for s in sw], [s["has_f1"] for s in sw], color=col[k], lw=1.6, label=short[k])
        t = m[k]["tuned"]
        ax.scatter(
            [t["no_acc"]], [t["has_f1"]], color=col[k], s=28, zorder=4, edgecolor="white", linewidth=0.8
        )
    ax.set_xlabel("NoAns accuracy (%)")
    ax.set_ylabel("HasAns F1 (%)")
    ax.legend(loc="lower left", fontsize=7.5)
    ax.set_title("Moving the null threshold, dot = tuned value", fontsize=8.5, loc="left")
    fig.savefig(out / "hasno.png")
    plt.close(fig)


def recall(r):
    ks = [1, 2, 3, 5, 10]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    cm = {"bm25": "#2a78d6", "dense": "#eb6834", "hybrid": "#1baf7a"}
    for ax, w in zip(axs, [50, 100, 200]):
        d = r["retrieval"][f"test_{w}"]
        for k in ["bm25", "dense", "hybrid"]:
            if k in d:
                ax.plot(
                    ks,
                    d[k],
                    marker="o",
                    ms=3.5,
                    lw=1.6,
                    color=cm[k],
                    label={"bm25": "BM25", "dense": "MiniLM", "hybrid": "BM25 + MiniLM"}[k],
                )
        ax.set_title(f"{w}-word chunks\n({d['n_chunks']:.0f} per article)", fontsize=8.5)
        ax.set_xlabel("k (chunks retrieved)")
        ax.set_xticks(ks)
        ax.set_ylim(0, 1.02)
    axs[0].set_ylabel("Recall@k")
    axs[0].legend(loc="lower right", fontsize=7.5)
    fig.savefig(out / "recall.png")
    plt.close(fig)


def ood(m):
    ks = [
        k
        for k in [
            "baseline",
            "distilbert",
            "tinyroberta",
            "roberta-base",
            "deberta-base",
            "roberta-large",
            "student",
        ]
        if k in m
    ]
    sets = data.ood_sets
    names = {"NewsQA": "NewsQA", "NaturalQuestionsShort": "Natural Questions", "TriviaQA-web": "TriviaQA-web"}
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    w = 0.8 / (len(sets) + 1)
    shade = ["#2a78d6", "#1baf7a", "#eb6834"]
    for j, s in enumerate(["SQuAD 2.0 (HasAns)"] + sets):
        v = []
        for k in ks:
            if j == 0:
                v.append(m[k]["asis" if k == "baseline" else "tuned"]["has_f1"])
            else:
                v.append(m[k]["ood"][s]["forced"]["f1"])
        ax.bar(
            np.arange(len(ks)) + (j - len(sets) / 2) * w,
            v,
            w * 0.92,
            label=names.get(s, s),
            color="#9a958a" if j == 0 else shade[j - 1],
        )
    ax.set_xticks(
        range(len(ks)),
        [short[k].replace(" (ours)", "").replace("MiniLMv2 + KD", "MiniLMv2+KD") for k in ks],
        rotation=18,
        ha="right",
    )
    ax.set_ylabel("F1 (answer forced)")
    ax.legend(ncol=4, fontsize=7.5, loc="upper left")
    ax.set_ylim(0, 100)
    fig.savefig(out / "ood.png")
    plt.close(fig)


def reliability(m):
    k = "student"
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    for ax, nm, ttl in [(axs[0], "raw", "Raw scores"), (axs[1], "cal", "After the two logistic fits")]:
        r = m[k][f"rel_{nm}"]
        c, a, n = np.array(r["conf"], float), np.array(r["acc"], float), np.array(r["n"])
        ok = n > 20
        ax.plot([0, 1], [0, 1], color="#9a958a", lw=1, ls="--")
        ax.plot(c[ok], a[ok], marker="o", ms=4, lw=2, color=col[k])
        ax.set_title(f"{ttl}, ECE {m[k]['ece_' + nm]:.3f}", fontsize=8.5)
        ax.set_xlabel("Confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("Fraction correct")
    fig.savefig(out / "reliability.png")
    plt.close(fig)


def docfig(d):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    ks = [1, 2, 3, 5, 10]
    cm = {"bm25": "#2a78d6", "dense": "#eb6834", "hybrid": "#1baf7a"}
    for ax, key in zip(axs, ["student", "roberta-large"]):
        for mth in ["bm25", "dense", "hybrid"]:
            v = [d["read"].get(f"{key}|{mth}|{k}", {}).get("f1", np.nan) for k in ks]
            ax.plot(
                ks,
                v,
                marker="o",
                ms=3.5,
                lw=1.6,
                color=cm[mth],
                label={"bm25": "BM25", "dense": "MiniLM", "hybrid": "BM25 + MiniLM"}[mth],
            )
        o = d.get("oracle", {}).get(key)
        if o:
            ax.axhline(o, color="#9a958a", ls="--", lw=1.2, label="Gold paragraph")
        ax.set_title(short[key].replace(" (ours)", ""), fontsize=8.5)
        ax.set_xlabel("k (chunks read)")
        ax.set_xticks(ks)
    axs[0].set_ylabel("End-to-end F1 (%)")
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        fontsize=7.5,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
    )
    fig.savefig(out / "doc.png")
    plt.close(fig)


def main():
    out.mkdir(parents=True, exist_ok=True)
    m = load("results/metrics.json")
    b = load("results/bench.json") if Path("results/bench.json").exists() else {}
    o = load("results/onnx.json") if Path("results/onnx.json").exists() else {}
    tradeoff(m, b, o)
    hasno(m)
    ood(m)
    reliability(m)
    if Path("results/retrieval.json").exists():
        recall(load("results/retrieval.json"))
    if Path("results/doc.json").exists():
        docfig(load("results/doc.json"))


if __name__ == "__main__":
    main()
