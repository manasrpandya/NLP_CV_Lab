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
        (out / f"{name}.tex").write_text(tex(t))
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
