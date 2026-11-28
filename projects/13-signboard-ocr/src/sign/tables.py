import argparse
from pathlib import Path

from labcore import dump, load

root = Path("results")
out = Path("report/tables")
methods = {"tesseract": "Tesseract (default)", "sparse": "Tesseract (sparse)", "paddle": "PaddleOCR"}
langs = {"en": "English", "hi": "Hindi"}
fields = ["precision", "recall", "hmean", "word_acc", "cer", "e2e"]
end = " \\\\"


def ocr_rows(ocr):
    for lang, language in langs.items():
        for key, model in methods.items():
            row = ocr[lang][key]
            yield [
                language,
                model,
                *(f"{100 * row[field]:.1f}" for field in fields),
                f"{row['ms']:.0f}",
                f"{row['p90_ms']:.0f}",
            ]


def mt_rows(mt):
    labels = {"transcript": "Checked transcript", **methods}
    for lang, direction in (("en", r"English $\to$ Hindi"), ("hi", r"Hindi $\to$ English")):
        for key, name in labels.items():
            val = mt[lang]["scores"][key]
            yield [
                direction,
                name,
                str(val["nonempty"]),
                f"{val['chrf']:.1f}",
                f"{val['ms']:.0f}" if val["ms"] is not None else "--",
            ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--web", type=Path)
    parser.add_argument("--readme", type=Path)
    args = parser.parse_args()
    ocr, mt, diag = (load(root / f"{name}.json") for name in ("ocr", "translation", "diagnostics"))
    out.mkdir(parents=True, exist_ok=True)
    rows = list(ocr_rows(ocr))
    (out / "ocr.tex").write_text("\n".join(" & ".join(r) + end for r in rows) + "\n\\bottomrule\n")
    (out / "mt.tex").write_text("\n".join(" & ".join(r) + end for r in mt_rows(mt)) + "\n\\bottomrule\n")
    split_rows = []
    for lang, language in langs.items():
        model = ocr[lang]["paddle"]
        lo, hi = diag[lang]["e2e_delta_ci"]
        split_rows.append(
            f"{language} & {model['images']} & {model['words']} & {100 * model['raw_hmean']:.1f} & "
            f"{100 * model['hmean']:.1f} & [{100 * lo:.1f}, {100 * hi:.1f}]{end}"
        )
    (out / "split.tex").write_text("\n".join(split_rows) + "\n\\bottomrule\n")
    if args.web:
        dump({"ocr": ocr, "mt": {lang: mt[lang]["scores"] for lang in langs}}, args.web)
    if args.readme:
        marker = "<!-- results table -->"
        before, _, after = args.readme.read_text().split(marker)
        table = [
            "| set | reader | precision | recall | h-mean | crop accuracy | CER | "
            "full photo accuracy | median ms | p90 ms |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *(
                "| " + " | ".join(r[0].lower() if i == 0 else val for i, val in enumerate(r)) + " |"
                for r in rows
            ),
            "",
            "| direction | checked transcript | PaddleOCR | Tesseract (default) | Tesseract (sparse) |",
            "|---|---:|---:|---:|---:|",
        ]
        for lang, name in (("en", "english to hindi"), ("hi", "hindi to english")):
            scores = mt[lang]["scores"]
            vals = [f"{scores[k]['chrf']:.1f}" for k in ("transcript", "paddle", "tesseract", "sparse")]
            table.append("| " + " | ".join([name, *vals]) + " |")
        args.readme.write_text(before + marker + "\n\n" + "\n".join(table) + "\n\n" + marker + after)


if __name__ == "__main__":
    main()
