import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from labcore import load

counts = {"test": 12, "flores": 8}
models = ("marian", "tuned")
labels = {
    "adequate": "Adequate",
    "lexical": "Wrong sense or terminology",
    "omission": "Omission",
    "addition": "Unsupported addition",
    "entity": "Name, number or amount",
    "grammar": "Grammar or fluency",
}


def sample(root, seed):
    rng = np.random.default_rng(seed)
    for split, n in counts.items():
        rows = [load(root / f"{m}-{split}.json") for m in models]
        for i in sorted(rng.choice(len(rows[0]), n, replace=False)):
            a, b = (r[i] for r in rows)
            assert (a["en"], a["ref"]) == (b["en"], b["ref"])
            yield {
                "split": split,
                "index": int(i),
                "en": a["en"],
                "ref": a["ref"],
                "marian": a["pred"],
                "tuned": b["pred"],
            }


def table(rows):
    types = {m: Counter(row[f"{m}_label"] for row in rows) for m in models}
    return "\n".join(
        [r"\begin{tabular}{lrr}", r"\toprule", r"Main label & Original & Fine-tuned \\", r"\midrule"]
        + [
            f"{name} & {types['marian'][lbl]} & {types['tuned'][lbl]} " + r"\\"
            for lbl, name in labels.items()
        ]
        + [r"\bottomrule", r"\end{tabular}", ""]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, default=Path("runs/predictions"))
    ap.add_argument("--audit", type=Path)
    ap.add_argument("--table", type=Path)
    ap.add_argument("--seed", type=int, default=91)
    args = ap.parse_args()
    if args.audit:
        rows = load(args.audit)
        if len(rows) != sum(counts.values()) or not all(
            r[f"{m}_label"] in labels for r in rows for m in models
        ):
            raise ValueError("expected one main label per model for each sampled sentence")
        contents = table(rows)
        if args.table:
            args.table.write_text(contents)
        else:
            print(contents)
    else:
        for row in sample(args.predictions, args.seed):
            print(f"\n{row['split']} {row['index']}")
            for key in ("en", "ref", *models):
                print(f"{key:>8} {row[key]}")


if __name__ == "__main__":
    main()
