import json
import subprocess
from pathlib import Path

import cv2 as cv
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import samples
from .metrics import norm
from .ocr import crop

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

root = Path("results")
out = Path("report/figs")
langs = {"en": "English", "hi": "Hindi"}
colors = {"tesseract": "#797d87", "paddle": "#00847d"}
plt.rcParams.update(
    {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 180}
)


def load(lang):
    return json.loads((root / f"predictions-{lang}.json").read_text())


def cer(words):
    return sum(x["edits"] for x in words) / sum(x["chars"] for x in words) if words else None


def diagnostics(runs):
    stats = {}
    for lang, rows in runs.items():
        pw = [x for row in rows["paddle"] for x in row["oracle"]]
        tw = [x for row in rows["tesseract"] for x in row["oracle"]]
        lo, hi = np.quantile([word["sharp"] for word in pw], [1 / 3, 2 / 3])
        groups = {
            "all": lambda x: True,
            "low": lambda x, lo=lo: x["sharp"] < lo,
            "mid": lambda x, lo=lo, hi=hi: lo <= x["sharp"] < hi,
            "high": lambda x, hi=hi: x["sharp"] >= hi,
            "<5°": lambda x: x["angle"] < 5,
            "5–15°": lambda x: 5 <= x["angle"] < 15,
            "≥15°": lambda x: x["angle"] >= 15,
        }
        bins = {}
        for name, keep in groups.items():
            p, t = [x for x in pw if keep(x)], [x for x in tw if keep(x)]
            bins[name] = {"n": len(p), "paddle": cer(p), "tesseract": cer(t)}
        n = np.array([row["n"] for row in rows["paddle"]])
        gap = np.array([p["exact"] - t["exact"] for p, t in zip(rows["paddle"], rows["sparse"], strict=True)])
        idx = np.random.default_rng(13).integers(len(n), size=(2000, len(n)))
        ci = np.quantile(gap[idx].sum(1) / n[idx].sum(1), [0.025, 0.975])
        stats[lang] = {"bins": bins, "blur_cutoffs": [float(lo), float(hi)], "e2e_delta_ci": ci.tolist()}
    return stats


def plot_cer(stats):
    fig, axs = plt.subplots(2, 3, figsize=(7.3, 4.65), sharey=True, layout="constrained")
    groups = [("all",), ("low", "mid", "high"), ("<5°", "5–15°", "≥15°")]
    titles = ("All crops", "Sharpness tercile", "Word angle")
    for i, lang in enumerate(langs):
        for j, (group, title) in enumerate(zip(groups, titles, strict=True)):
            ax = axs[i, j]
            x = np.arange(len(group))
            tick = [f"{k if k != 'all' else langs[lang]}\n(n={stats[lang]['bins'][k]['n']})" for k in group]
            for k, (method, name) in enumerate([("tesseract", "Tesseract"), ("paddle", "PaddleOCR")]):
                ys = [stats[lang]["bins"][b][method] for b in group]
                ax.bar(
                    x + (k - 0.5) * 0.36,
                    [100 * y if y is not None else 0 for y in ys],
                    0.36,
                    color=colors[method],
                    label=name,
                )
            ax.set_xticks(x, tick, fontsize=8)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"{langs[lang]} CER (%)")
            ax.grid(axis="y", alpha=0.18)
    axs[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(out / "cer.pdf")
    plt.close(fig)


def plot_overlay(runs):
    picked = {"en": "img_10.jpg", "hi": "b80cd7d1-a0bb-54c8-8d44-0a2468a6625e"}
    fig, axs = plt.subplots(2, 3, figsize=(7.3, 4.15), layout="constrained")
    for i, (lang, name) in enumerate(picked.items()):
        s = next(s for s in samples(lang) if s.name == name)
        for ax, model, label in zip(
            axs[i], ("gt", "sparse", "paddle"), ("Annotation", "Tesseract (sparse)", "PaddleOCR"), strict=True
        ):
            ax.imshow(cv.cvtColor(s.im, cv.COLOR_BGR2RGB))
            ax.axis("off")
            ax.set_title(f"{langs[lang]} · {label}", fontsize=8)
            if model == "gt":
                boxes = [(w.quad, w.text != "###") for w in s.words]
            else:
                row = next(row for row in runs[lang][model] if row["image"] == name)
                hits = set(row["pairs"].values())
                boxes = [(w["quad"], j in hits) for j, w in enumerate(row["pred"])]
            for q, hit in boxes:
                ax.add_patch(Polygon(q, fill=False, linewidth=0.85, color="#40f9df" if hit else "#ffae42"))
            xy = np.concatenate([w.quad for w in s.words if w.text != "###"])
            x, y = xy.min(axis=0)
            r, b = xy.max(axis=0)
            pad = min(s.im.shape[:2]) * 0.11
            ax.set_xlim(max(0, x - pad), min(s.im.shape[1], r + pad))
            ax.set_ylim(min(s.im.shape[0], b + pad), max(0, y - pad))
    fig.savefig(out / "overlay.pdf")
    plt.close(fig)


def gallery(runs):
    fonts = {}
    for key, family in (("en", "sans-serif"), ("hi", "Noto Sans Devanagari")):
        path = subprocess.check_output(["fc-match", "-f", "%{file}", family], text=True)
        fonts[key] = ImageFont.truetype(path, 25)
    canvas = Image.new("RGB", (1020, 400), "#f4f6f7")
    draw = ImageDraw.Draw(canvas)
    cases = []
    for k, (lang, rows) in enumerate(runs.items()):
        subs, misses = [], []
        by_image = {row["image"]: row for row in rows["paddle"]}
        for s in samples(lang):
            row = by_image.get(s.name)
            if row:
                for word in row["oracle"]:
                    i = word["i"]
                    gt = s.words[i]
                    if word["edits"] == 1 and word["chars"] >= 4 and word["text"]:
                        subs.append((s.name, crop(s.im, gt.quad), gt.text, word["text"]))
                    if str(i) not in row["pairs"] and word["correct"] and word["chars"] >= 4:
                        misses.append((s.name, crop(s.im, gt.quad), gt.text, word["text"]))
            if subs and misses:
                break
        for j, (label, choices) in enumerate([("Substitution", subs), ("Missed box", misses)]):
            name, patch, ref, pred = choices[0]
            patch = Image.fromarray(cv.cvtColor(patch, cv.COLOR_BGR2RGB))
            patch = patch.resize((patch.width * 2, patch.height * 2))
            patch.thumbnail((465, 87), Image.Resampling.LANCZOS)
            x, y = 18 + k * 510, 9 + j * 200
            draw.text((x, y), f"{langs[lang]} · {label}", fill="#005f57", font=fonts["en"])
            canvas.paste(patch, (x, y + 42))
            for dy, heading, token in ((133, "Reference", ref), (161, "Crop read", pred)):
                draw.text((x, y + dy), heading, fill="#202a30", font=fonts["en"])
                draw.text((x + 143, y + dy), token, fill="#202a30", font=fonts[lang])
            cases.append(dict(lang=lang, image=name, kind=label, reference=norm(ref), crop_read=norm(pred)))
    canvas.save(out / "errors.png")
    return cases


def main():
    out.mkdir(parents=True, exist_ok=True)
    runs = {lang: load(lang) for lang in langs}
    stats = diagnostics(runs)
    plot_cer(stats)
    plot_overlay(runs)
    stats["gallery"] = gallery(runs)
    (root / "diagnostics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
