import argparse
import json
from pathlib import Path

labels = {
    "cnn": "CNN + LSTM",
    "vit": "ViT + GPT-2",
    "blip": "BLIP-base",
    "git": "GIT-base",
    "vitgpt2": "ViT-GPT2-COCO",
}
modes = {"greedy": "Greedy", "beam": "Beam", "nucleus": "Nucleus"}
fields = {
    "bleu1": "B1",
    "bleu2": "B2",
    "bleu3": "B3",
    "bleu4": "B4",
    "meteor": "METEOR",
    "rouge": "ROUGE-L",
    "cider": "CIDEr",
    "clip": "CLIPScore",
    "vocab": "Vocab",
    "distinct1": "Dist-1",
    "distinct2": "Dist-2",
    "ms": "Batch ms/img",
    "single_ms_median": "Single ms",
}


def load(root):
    found = []
    for p in sorted(root.glob("*.json")):
        r = json.loads(p.read_text())
        if isinstance(r, dict) and r.get("kind") in labels and "cider" in r:
            found.append(r)
    return sorted(
        found, key=lambda r: (r["dataset"], list(labels).index(r["kind"]), list(modes).index(r["mode"]))
    )


def number(x, field):
    if x is None:
        return "--"
    if field in {"vocab", "images"}:
        return str(x)
    return f"{x:.1f}" if field in {"ms", "single_ms_median"} else f"{x:.3f}"


def table(rows, keys):
    head = ["Model", "Decoding", "Images", *(fields[k] for k in keys)]
    out = [
        [labels[r["kind"]], modes[r["mode"]], str(r["images"]), *(number(r.get(k), k) for k in keys)]
        for r in rows
    ]
    return head, out


def latex(head, rows):
    return "\n".join(
        [
            r"\begin{tabular}{ll" + "r" * (len(head) - 2) + "}",
            r"\toprule",
            " & ".join(head) + r" \\",
            r"\midrule",
            *(" & ".join(r) + r" \\" for r in rows),
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--site", type=Path)
    args = p.parse_args()
    rows = load(args.results)
    out = Path("report/tables")
    out.mkdir(parents=True, exist_ok=True)
    main_rows = [r for r in rows if r["dataset"].startswith("flickr8k")]
    other = [r for r in rows if r["dataset"].startswith("flickr30k")]
    for name, selected, keys in [
        ("overlap", main_rows, ["bleu1", "bleu2", "bleu3", "bleu4", "meteor", "rouge", "cider", "clip"]),
        ("diversity", main_rows, ["vocab", "distinct1", "distinct2", "ms", "single_ms_median"]),
        ("transfer", other, ["bleu4", "meteor", "rouge", "cider", "clip", "single_ms_median"]),
    ]:
        head, vals = table(selected, keys)
        (out / f"{name}.tex").write_text(latex(head, vals))
        if name == "overlap":
            for r in [head, ["---"] * len(head), *vals]:
                print("| " + " | ".join(r) + " |")
    if other:
        (out / "has-transfer.tex").write_text("% Flickr30k experiments available\n")
    if args.site:
        args.site.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
