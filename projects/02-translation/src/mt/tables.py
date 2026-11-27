import argparse
from pathlib import Path

from labcore import dump, load

from mt.data import read

names = {
    "gru": "Attention GRU",
    "transformer": "Scratch Transformer",
    "marian": "Original Marian",
    "tuned": "Fine-tuned Marian",
    "nllb": "NLLB-200 600M",
}
sets = {"test": "IITB test", "flores": "FLORES-200 devtest"}
cols = ["Model", "Test set", "$n$", "BLEU", "chrF++", "Length ratio", "ms/sentence"]


def results(root):
    return [load(root / f"{k}.json") for k in names if (root / f"{k}.json").exists()]


def rows(all_rows):
    for row in all_rows:
        for split, name in sets.items():
            s = row["sets"][split]
            yield [
                names[row["kind"]],
                name,
                str(s["n"]),
                f"{s['bleu']:.2f}",
                f"{s['chrf']:.2f}",
                f"{s['ratio']:.2f}",
                f"{s['ms']:.2f}",
            ]


def latex(all_rows):
    contents = ["\\begin{tabular}{llrrrrr}", "\\toprule", " & ".join(cols) + r" \\", "\\midrule"]
    contents.extend(" & ".join(row) + r" \\" for row in rows(all_rows))
    contents.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(contents)


def markdown(all_rows):
    table = [
        "| " + " | ".join(x.lower() for x in cols).replace("$", "") + " |",
        "| " + " | ".join(["---"] * 7) + " |",
    ]
    table.extend("| " + " | ".join(row) + " |" for row in rows(all_rows))
    return "\n".join(table)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--report", type=Path, default=Path("report"))
    ap.add_argument("--web", type=Path)
    args = ap.parse_args()
    result = results(args.results)
    (args.report / "scores.tex").write_text(latex(result))
    print(markdown(result))
    if args.web:
        by_kind = {row["kind"]: row for row in result}
        dump(
            [{"kind": row["kind"], "device": row["device"], "sets": row["sets"]} for row in result],
            args.web / "results.json",
        )
        pairs = read(Path("scripts/samples.jsonl"))
        scratch = {r["source"]: r["text"] for r in by_kind["transformer"]["examples"]}
        tuned = {r["source"]: r["text"] for r in by_kind["tuned"]["examples"]}
        dump(
            [{"source": s, "label": label, "scratch": scratch[s], "tuned": tuned[s]} for s, label in pairs],
            args.web / "samples.json",
        )


if __name__ == "__main__":
    main()
