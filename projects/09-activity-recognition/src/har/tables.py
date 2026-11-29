import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

names = {
    "frame": "Single frame",
    "vote": "Frame majority vote",
    "mean": "Mean pool",
    "gru": "GRU",
    "transformer": "Temporal Transformer",
    "clip": "Zero-shot CLIP",
    "videomae": "VideoMAE",
}
heads = ("mean", "gru", "transformer")


def load_metrics():
    return json.loads(Path("results/metrics.json").read_text())


def pct(v):
    return str((100 * Decimal(str(v))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def ms(v):
    return f"{v:.3f}" if v < 1 else f"{v:.1f}"


def tabular(columns, header, rows):
    return "\n".join(
        [
            rf"\begin{{tabular}}{{{columns}}}",
            r"\toprule",
            header + r" \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )


def main():
    res = load_metrics()
    methods = dict(res["methods"])
    rows = dict(names)
    if "quantized_onnx" in res:
        r = res["quantized_onnx"]
        methods["quantized_onnx"] = r
        rows["quantized_onnx"] = f"Quantised DINOv2 + {names[r['method']]} (ONNX)"
    md = [
        "| method | unit | top-1 (%) | top-5 (%) |",
        "|---|---|---:|---:|",
    ]
    accuracy, latency = [], []
    for k, name in rows.items():
        if k not in methods:
            continue
        r = methods[k]
        unit = "frame" if k == "frame" else "clip"
        name_md = name.lower()
        for model in ("DINOv2", "GRU", "CLIP", "VideoMAE", "ONNX"):
            name_md = name_md.replace(model.lower(), model)
        top1, top5 = pct(r["top1"]), pct(r["top5"])
        md.append(f"| {name_md} | {unit} | {top1} | {top5} |")
        accuracy.append(f"{name} & {top1} & {top5} " + r"\\")
        head = ms(r["head_ms"]) if "head_ms" in r else "--"
        latency.append(f"{name} & {unit.capitalize()} & {ms(r['ms'])} & {head} " + r"\\")

    out = Path("report/tables")
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(tabular("lrr", r"Method & Top-1 (\%) & Top-5 (\%)", accuracy))
    (out / "latency.tex").write_text(tabular("llrr", "Method & Input & Total (ms) & CPU head (ms)", latency))
    if "onnx" in res:
        rows = []
        for k in heads:
            r = res["onnx"][k]
            value, exp = f"{max(r['max_abs'].values()):.2e}".split("e")
            err = rf"\({value} \times 10^{{{int(exp)}}}\)"
            rows.append(
                f"{names[k]} & {r['bytes'] / 1024:.1f} & {err} & "
                f"{r['changed_top1']} & {ms(r['cpu_head_ms'])} " + r"\\"
            )
        (out / "onnx.tex").write_text(
            tabular("lrrrr", "Head & KiB & Max. logit error & Top-1 changes & CPU (ms)", rows)
        )

    readme = Path("README.md")
    document = readme.read_text()
    replacement = "\n".join(["<!-- res -->", *md, "<!-- /res -->"])
    readme.write_text(re.sub(r"<!-- res -->.*?<!-- /res -->", replacement, document, flags=re.S))


if __name__ == "__main__":
    main()
