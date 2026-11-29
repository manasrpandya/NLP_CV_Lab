import re
from pathlib import Path

from labcore import dump, load

names = {
    "copy": "Copy input",
    "rules": "SymSpell + Rules",
    "pretrained": "Pretrained T5",
    "tuned": "Fine-tuned T5",
    "gated": "Fine-tuned T5 + Gate",
}
site = Path("../../web/lib/grammar-correction")


def pct(score):
    return f"{100 * score:.1f}" if score is not None else "--"


def write_rows(path, rows):
    path.write_text("".join(" & ".join(row) + " " + r"\\" + "\n" for row in rows), encoding="utf-8")


def tex_text(text):
    escapes = {c: "\\" + c for c in r"%&#_$\{\}" if c != "\\"}
    escapes["\\"] = r"\textbackslash{}"
    return "".join(escapes.get(c, c) for c in text)


def generate():
    m = load("results/metrics.json")
    methods = m["methods"]
    path = Path("report/tables")
    path.mkdir(parents=True, exist_ok=True)
    table = [
        [names[k], *(pct(r[q]) for q in ("p", "r", "f05")), pct(r["gleu"]["mean"]), pct(r["overcorrection"])]
        for k, r in methods.items()
    ]
    write_rows(path / "main.tex", table)
    types = methods["tuned"]["types"]
    common = sorted(types, key=lambda t: -(types[t]["tp"] + types[t]["fn"]))[:12]
    write_rows(
        path / "categories.tex",
        [
            [
                t.replace("_", r"\_"),
                str(types[t]["tp"] + types[t]["fn"]),
                *(pct(types[t][q]) for q in ("p", "r", "f05")),
                *(pct(methods["gated"]["types"].get(t, {}).get(q)) for q in ("p", "r", "f05")),
            ]
            for t in common
        ],
    )
    detector = m["detector"]
    write_rows(
        path / "detection.tex",
        [
            ["Held-out training", *(pct(detector["validation"][q]) for q in ("p", "r", "f05"))],
            ["BEA development", *(pct(detector["bea"][q]) for q in ("p", "r", "f05"))],
        ],
    )
    train = [load(f"results/train_{task}.json") for task in ("detect", "correct")]
    write_rows(
        path / "training.tex",
        [
            [
                "ELECTRA-small" if r["task"] == "detect" else "T5-small",
                f"{r['train']:,}",
                str(len(r["epochs"])),
                str(r["batch"]),
                f"{r['lr']:g}",
                f"{r['seconds'] / 60:.1f}",
                f"{r['vram_mib']:,}",
            ]
            for r in train
        ],
    )
    det = load("results/onnx_detect.json")
    cor = load("results/onnx_correct.json")
    write_rows(path / "examples.tex", [[tex_text(r[k]) for k in ("source", "onnx")] for r in cor["examples"]])
    (path / "values.tex").write_text(
        f"\\newcommand{{\\tokcut}}{{{detector['threshold']:.2f}}}\n"
        f"\\newcommand{{\\gatecut}}{{{m['gate']['threshold']:.2f}}}\n"
        f"\\newcommand{{\\gateSent}}{{{methods['gated']['sentences_processed']:,}}}\n"
        f"\\newcommand{{\\detSize}}{{{det['bytes'] / 1e6:.1f}}}\n"
        f"\\newcommand{{\\corSize}}{{{cor['bytes'] / 1e6:.1f}}}\n"
        f"\\newcommand{{\\detAgree}}{{{pct(det['word_label_agreement_05'])}\\%}}\n"
        f"\\newcommand{{\\corAgree}}{{{pct(cor['sentence_agreement'])}\\%}}\n"
        f"\\newcommand{{\\detMs}}{{{det['median_ms']:.1f}}}\n"
        f"\\newcommand{{\\corMs}}{{{cor['median_ms']:.1f}}}\n",
        encoding="utf-8",
    )
    head = ["method", "BEA precision", "recall", "F0.5", "JFLEG GLEU", "clean changed"]
    md_rows = [[name.casefold().replace("t5", "T5"), *r] for name, *r in table]
    lines = ["| " + " | ".join(row) + " |" for row in [head, ["---"] * len(head), *md_rows]]
    readme = Path("README.md")
    readme.write_text(
        re.sub(
            r"<!-- res -->.*<!-- /res -->",
            "<!-- res -->\n" + "\n".join(lines) + "\n<!-- /res -->",
            readme.read_text(encoding="utf-8"),
            flags=re.S,
        ),
        encoding="utf-8",
    )
    if site.is_dir():
        dump({"methods": methods, "detector": detector["bea"]}, site / "data.json")
        dump({"token": detector["threshold"], "gate": m["gate"]["threshold"]}, site / "thresholds.json")


if __name__ == "__main__":
    generate()
