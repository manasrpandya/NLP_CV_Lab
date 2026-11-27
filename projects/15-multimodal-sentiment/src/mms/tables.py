import argparse
import re
from pathlib import Path

from labcore import dump, load

from mms.data import labels
from mms.train import names

cap = {
    "text": "RoBERTa caption only",
    "image": "CLIP image only",
    "late": "Equal late fusion",
    "late_tuned": "Tuned late fusion",
    "early": "Early CLIP fusion",
    "early_matched": "Early fusion + RoBERTa",
    "gate": "Gated fusion",
    "no_text": "Gate, zero caption",
    "no_image": "Gate, zero image",
}


def fmt(x):
    return "--" if x is None else f"{x:.3f}"


def tex(rows):
    return "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)


def write_summary(m, results, out):
    ms = m["models"]
    data = m["data"]
    clean = data["cleaning"]
    top = max(ms, key=lambda k: ms[k]["macro_f1"])
    gt = ms["gate"]
    ci = m["gate_ci_vs_equal"]
    ci_t = m["gate_ci_vs_text"]
    ci_e = m["gate_ci_vs_matched"]
    wt = m["gate_weight"]
    ch = m["changes"]
    group_a, group_d = gt["agree"], gt["disagree"]
    n = sum(map(sum, data["split_labels"].values()))
    text = {
        "cleaning": (
            f"The mirror contains {clean['media_pairs']:,} text--image pairs. "
            f"The loader retained {n:,} of {clean['label_rows']:,} IDs in the valid-pair list. "
            f"The retained posts span {data['groups']:,} duplicate groups. "
            f"The modality annotations differ for {data['modality_annotations_disagree']:,} retained posts."
        ),
        "summary": (
            f"Gated fusion scored {fmt(gt['accuracy'])} accuracy and {fmt(gt['macro_f1'])} macro-F1 "
            f"across {gt['n']} held-out posts. The highest macro-F1 was {fmt(ms[top]['macro_f1'])} "
            f"from {cap[top]}. The paired 95\\% group bootstrap interval for the macro-F1 difference "
            f"(gate minus comparator) was [{fmt(ci[0])}, {fmt(ci[1])}] relative to the equal average, "
            f"[{fmt(ci_t[0])}, {fmt(ci_t[1])}] relative to the caption, and "
            f"[{fmt(ci_e[0])}, {fmt(ci_e[1])}] relative to matched early fusion. "
            f"These intervals use 2,000 draws from the fixed test split."
        ),
        "disagreement": (
            f"The standalone predictions matched on {group_a['n']} test posts and disagreed on "
            f"{group_d['n']}. On disagreements the gate scored {fmt(group_d['macro_f1'])} macro-F1, "
            f"compared with {fmt(ms['late']['disagree']['macro_f1'])} for the equal average and "
            f"{fmt(ms['late_tuned']['disagree']['macro_f1'])} for the tuned constant blend. "
            f"The mean caption weight was {fmt(wt['agree']['mean'])} on agreements and "
            f"{fmt(wt['disagree']['mean'])} on disagreements. The 10th to 90th percentile range across "
            f"all posts was {fmt(wt['all']['quantiles'][0])} to {fmt(wt['all']['quantiles'][1])}."
        ),
        "changes": (
            f"Adding the image changed the caption-only label on {ch['n']} posts. "
            f"{ch['fixes']} changes matched the pooled annotation after an initial caption error. "
            f"{ch['breaks']} changed a correct caption prediction into an error. On disagreements the "
            f"gate matched the standalone image prediction {ch['gate_chooses_image_when_disagree']} times. "
            f"Zeroing the caption features gave {fmt(ms['no_text']['macro_f1'])} macro-F1. "
            f"Zeroing image features gave {fmt(ms['no_image']['macro_f1'])}."
        ),
    }
    onnx = load(results / "onnx.json")
    err = max(max(p["max_abs_error"].values()) for p in onnx["parity"])
    text["deployment"] = (
        f"The export contains {m['gate_parameters']:,} learned parameters, including both probes, "
        f"and occupies {onnx['bytes'] / 1000:.1f} kB. I checked ONNX Runtime against PyTorch on held-out "
        f"batches of size 1 and 17. The largest absolute difference across all outputs was "
        f"${err:.2g}$."
    )
    p = results / "browser.json"
    if p.exists():
        q = load(p)
        z = q["models"]["fused"]
        text["deployment"] += (
            f" With the browser's int8 encoder graphs and Python preprocessing on {q['n']} test posts, "
            f"the combined label matched the original encoders on {100 * z['label_agreement']:.1f}\\% "
            f"of posts. Macro-F1 was {fmt(z['quantized']['macro_f1'])} for those graphs and "
            f"{fmt(z['native']['macro_f1'])} for the original encoder features. "
            f"The mean absolute change in caption weight was {fmt(q['mean_caption_weight_abs_error'])}."
        )
    for file, value in text.items():
        (out / f"{file}.tex").write_text(value + "\n")


def make(results, site):
    m = load(results / "metrics.json")
    ms = m["models"]
    rows = [(k, x) for k, x in ms.items()]
    table = "| method | accuracy | macro-f1 | agree f1 | disagree f1 |\n|---|---:|---:|---:|---:|"
    values = [
        (
            k,
            fmt(r["accuracy"]),
            fmt(r["macro_f1"]),
            fmt(r["agree"]["macro_f1"]),
            fmt(r["disagree"]["macro_f1"]),
        )
        for k, r in rows
    ]
    for k, *r in values:
        table += "\n| " + " | ".join([names[k], *r]) + " |"
    readme = Path("README.md")
    if readme.exists():
        s = readme.read_text()
        s = re.sub(
            r"<!-- results -->.*?<!-- /results -->",
            lambda _: f"<!-- results -->\n{table}\n<!-- /results -->",
            s,
            flags=re.S,
        )
        readme.write_text(s)
    out = Path("report/tables")
    out.mkdir(parents=True, exist_ok=True)
    tabs = {
        "main": [(cap[k], *v) for k, *v in values],
        "classes": [(cap[k], *(fmt(r["per_class"][label]["f1"]) for label in labels)) for k, r in rows],
        "data": [(s.title(), *v, sum(v)) for s, v in m["data"]["split_labels"].items()],
        "annotators": [
            (
                cap[k],
                *(
                    fmt(r[f"annotator_{split}"][q])
                    for split in ("agree", "disagree")
                    for q in ("accuracy", "macro_f1")
                ),
            )
            for k, r in rows
            if k in ("text", "image", "late", "gate")
        ],
        "subsets": [
            (cap[k], *(fmt(r[split]["accuracy"]) for split in ("agree", "disagree"))) for k, r in rows
        ],
        "gate": [
            (s.replace("_", " ").capitalize(), fmt(r["mean"]), fmt(r["median"]), *map(fmt, r["quantiles"]))
            for s, r in m["gate_weight"].items()
        ],
    }
    for name, t in tabs.items():
        (out / f"{name}.tex").write_text(tex(t) + r"\bottomrule" + "\n")
    write_summary(m, results, out)
    if site is not None:
        keys = ("text", "image", "late", "late_tuned", "early", "early_matched", "gate")
        fields = ("n", "accuracy", "macro_f1")
        dump(
            {
                "rows": [
                    {
                        "method": k,
                        "label": names[k],
                        **{q: ms[k][q] for q in fields},
                        **{s: {q: ms[k][s][q] for q in fields} for s in ("agree", "disagree")},
                    }
                    for k in keys
                ],
            },
            site,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--site", type=Path)
    cfg = ap.parse_args()
    make(cfg.results, cfg.site)


if __name__ == "__main__":
    main()
