import argparse
from pathlib import Path

from labcore import dump, load


def tex_table(path, columns, labels, rows):
    def line(values):
        return " & ".join(values) + r" \\" + "\n"

    with path.open("w") as f:
        f.write(r"\begin{tabular}{" + columns + "}\n" + "\\toprule\n")
        f.write(line(labels) + "\\midrule\n")
        for row in rows:
            f.write(line(row))
        f.write("\\bottomrule\n\\end{tabular}\n")


def write_tables(detection, structure):
    out = Path("report/tables")
    out.mkdir(parents=True, exist_ok=True)
    names = {"morphology": "OpenCV morphology", "transformer": "Table Transformer (INT8 ONNX)"}
    det_rows = [(names[key], row) for key, row in detection["metrics"].items()]
    cuda = Path("results/detection-cuda.json")
    if cuda.is_file():
        det_rows.append(("Table Transformer (FP32 CUDA)", load(cuda)["metrics"]["transformer"]))
    tex_table(
        out / "detection.tex",
        "lrrr",
        ["Method", "AP@0.50", "AP@0.75", "Median (ms)"],
        [
            [name, f"{row['ap50']:.3f}", f"{row['ap75']:.3f}", f"{row['median_ms']:.0f}"]
            for name, row in det_rows
        ],
    )
    tex_table(
        out / "structure.tex",
        "lrrrrr",
        ["Group", "$n$", "Intersections", "+ Spans", "Cell exact", "Exact if aligned"],
        [
            [
                name.capitalize(),
                str(row["tables"]),
                f"{row['teds_grid']:.3f}",
                f"{row['teds_merged']:.3f}",
                f"{row['cell_accuracy']:.3f}",
                f"{row['aligned_cell_accuracy']:.3f}",
            ]
            for name, row in structure["metrics"].items()
        ],
    )
    d, s = detection["metrics"], structure["metrics"]["all"]
    macros = {
        "Pages": detection["pages"],
        "PageTables": detection["tables"],
        "Crops": s["tables"],
        "NonemptyCells": s["nonempty"],
        "AlignedCells": s["aligned"],
        "CorrectCells": s["correct"],
        "MorphAP": f"{100 * d['morphology']['ap50']:.1f}",
        "TransformerAP": f"{100 * d['transformer']['ap50']:.1f}",
        "CellAccuracy": f"{100 * s['cell_accuracy']:.1f}",
        "AlignedAccuracy": f"{100 * s['aligned_cell_accuracy']:.1f}",
        "StructureMS": f"{structure['median_model_ms']:.0f}",
        "OcrSeconds": f"{structure['median_ocr_ms'] / 1000:.2f}",
    }
    with (out / "numbers.tex").open("w") as f:
        for key, value in macros.items():
            f.write(f"\\newcommand{{\\n{key}}}{{{value}}}\n")


def write_parity():
    out = Path("report/tables")
    rows = []
    for backend in ("cpu", "cuda"):
        path = Path(f"results/parity-{backend}.json")
        if not path.is_file():
            continue
        for kind, records in load(path)["samples"].items():
            notes = list(records.values())
            matched = sum(r["matched"] for r in notes)
            mean = sum((r["mean_iou"] or 0) * r["matched"] for r in notes) / max(matched, 1)
            nr = sum(r["torch"] for r in notes)
            no = sum(r["onnx"] for r in notes)
            rows.append([backend.upper(), kind.capitalize(), str(nr), str(no), str(matched), f"{mean:.3f}"])
    if rows:
        tex_table(
            out / "parity.tex",
            "llrrrr",
            ["PyTorch", "Model", "FP32 boxes", "INT8 boxes", "Pairs", "IoU"],
            rows,
        )


def write_readme(detection, structure):
    path = Path("README.md")
    before, rest = path.read_text().split("<!-- results:start -->", 1)
    _, after = rest.split("<!-- results:end -->", 1)
    rows = [
        "| method | AP@0.50 | AP@0.75 |",
        "|---|---:|---:|",
    ]
    for name, row in detection["metrics"].items():
        label = "ruled lines" if name == "morphology" else "Table Transformer INT8"
        rows.append(f"| {label} | {row['ap50']:.3f} | {row['ap75']:.3f} |")
    rows += [
        "",
        "| crops | structure-only TEDS with spans | exact cell text |",
        "|---|---:|---:|",
    ]
    for name, row in structure["metrics"].items():
        rows.append(f"| {name} ({row['tables']}) | {row['teds_merged']:.3f} | {row['cell_accuracy']:.1%} |")
    path.write_text(
        before + "<!-- results:start -->\n\n" + "\n".join(rows) + "\n\n<!-- results:end -->" + after
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=Path)
    args = parser.parse_args()
    detection = load("results/detection.json")
    structure = load("results/structure.json")
    write_tables(detection, structure)
    write_readme(detection, structure)
    write_parity()
    if args.site:
        dump(
            {
                "pages": detection["pages"],
                "tables": detection["tables"],
                "detection": detection["metrics"],
                "structure": structure["metrics"],
            },
            args.site,
        )


if __name__ == "__main__":
    main()
