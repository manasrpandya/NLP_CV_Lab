import argparse
import re

from labcore import dump, load

from lmk.data import here

res = here / "results"
tex = here / "report" / "tables"
methods = {"mean_shape": "Mean shape", "ours": "Heatmap network", "pipnet": "PIPNet reference"}
subsets = {
    "all": "All test faces",
    "pose": "Large pose",
    "expression": "Expression",
    "illumination": "Illumination",
    "makeup": "Makeup",
    "occlusion": "Occlusion",
    "blur": "Blur",
}


def pct(x):
    return f"{100 * x:.2f}"


def table(name, heads, rows, cols):
    out = [r"\begin{tabular}{" + cols + "}", r"\toprule", " & ".join(heads) + r" \\", r"\midrule"]
    out += [" & ".join(str(v) for v in row) + r" \\" for row in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    tex.mkdir(parents=True, exist_ok=True)
    (tex / f"{name}.tex").write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", action="store_true")
    a = ap.parse_args()
    wflw, detector, cew, onnx, train = [
        load(res / f"{n}.json") for n in ("wflw", "detector", "cew", "onnx", "train")
    ]
    loc, eyes = wflw["landmarks"], wflw["eyes"]
    summary = [
        [title, *[pct(loc[k]["all"][metric]) for metric in ("nme", "failure", "auc")]]
        for k, title in methods.items()
    ]
    table("landmarks", ["Method", "NME", "Failure", "AUC"], summary, "lrrr")
    table(
        "subsets",
        ["WFLW subset", "Faces", "Mean shape", "Heatmap", "PIPNet"],
        [
            [title, loc["ours"][s]["n"], *[pct(loc[k][s]["nme"]) for k in methods]]
            for s, title in subsets.items()
        ],
        "lrrrr",
    )
    table(
        "subsets-extra",
        ["WFLW subset", "Heatmap FR", "Heatmap AUC", "PIPNet FR", "PIPNet AUC"],
        [
            [title, *[pct(loc[k][s][m]) for k in ("ours", "pipnet") for m in ("failure", "auc")]]
            for s, title in subsets.items()
        ],
        "lrrrr",
    )
    table(
        "eyes",
        ["Method", "Eye recall", "Both eyes", "At least one", "Mean IoU", "Matched IoU"],
        [
            [
                lbl,
                *[
                    pct(eyes["all"][k][m])
                    for m in ("recall", "both", "at_least_one", "mean_iou", "matched_iou")
                ],
            ]
            for k, lbl in (("haar", "Haar cascade"), ("ours", "Heatmap contours"))
        ],
        "lrrrrr",
    )
    table(
        "detector",
        ["WFLW subset", "Faces", "Matched", "Recall", "NME on matched"],
        [
            [title, d["n"], d["matched"], pct(d["recall"]), pct(d["nme"])]
            for s, title in subsets.items()
            for d in [detector["subsets"][s]]
        ],
        "lrrrr",
    )
    table(
        "cew",
        ["Input", "Class", "Test faces", "Scored", "Correct", "Recall (scored)"],
        [
            [label, key.capitalize(), row["n"], row["scored"], row["correct"], pct(row["recall"])]
            for method, label in (("crops", "Given crop"), ("full_pipeline", "Detector crop"))
            for key in ("open", "closed")
            for row in [cew[method][key]]
        ],
        "llrrrr",
    )
    best = min(train["rows"], key=lambda row: row["nme"])
    fields = {
        "trainN": f"{train['n_train']:,}",
        "valN": f"{train['n_val']:,}",
        "epochs": str(len(train["rows"])),
        "bestEpoch": str(best["epoch"]),
        "valNME": pct(best["nme"]),
        "params": f"{train['params']:,}",
        "peakMem": f"{train['peak_mib']:.0f}",
        "trainMinutes": f"{train['sec'] / 60:.1f}",
        "earCut": f"{cew['threshold']:.3f}",
        "CEWBalanced": pct(cew["crops"]["balanced"]),
        "CEWDetected": pct(cew["full_pipeline"]["balanced"]),
        "CEWOverall": pct(cew["full_pipeline"]["all_correct"]),
        "netNME": pct(loc["ours"]["all"]["nme"]),
        "netFR": pct(loc["ours"]["all"]["failure"]),
        "netAUC": pct(loc["ours"]["all"]["auc"]),
        "pipNME": pct(loc["pipnet"]["all"]["nme"]),
        "poseFailure": pct(loc["ours"]["pose"]["failure"]),
        "poseNME": pct(loc["ours"]["pose"]["nme"]),
        "haarRecall": pct(eyes["all"]["haar"]["recall"]),
        "netRecall": pct(eyes["all"]["ours"]["recall"]),
        "onnxMB": f"{onnx['size_bytes'] / 1e6:.2f}",
        "onnxMS": f"{onnx['cpu_crop_median_ms']:.2f}",
        "onnxDiff": f"{onnx['max_abs_error']:.2g}",
        "detRecall": pct(detector["subsets"]["all"]["recall"]),
        "detNME": pct(detector["subsets"]["all"]["nme"]),
    }
    (tex / "numbers.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{val}}}\n" for k, val in fields.items())
    )
    if (res / "disjoint.json").exists():
        d = load(res / "disjoint.json")
        table(
            "disjoint",
            ["Test faces", "Faces", "Standard training NME", "Photo-disjoint NME"],
            [
                [label, d["standard"][k]["n"], pct(d["standard"][k]["nme"]), pct(d["disjoint"][k]["nme"])]
                for k, label in (
                    ("all", "All"),
                    ("shared", "Shared photo"),
                    ("unshared", "Unshared photo"),
                    ("pose", "Large pose"),
                )
            ],
            "lrrr",
        )
        n = f"{d['train']['n_train']:,}"
        nme = pct(d["disjoint"]["all"]["nme"])
        (tex / "disjoint-numbers.tex").write_text(
            f"\\newcommand{{\\disjointTrainN}}{{{n}}}\n\\newcommand{{\\disjointNME}}{{{nme}}}\n"
        )
    p = here / "README.md"
    if p.exists():
        readme = p.read_text()
        s = "\n| method | NME ↓ | failure ↓ | AUC ↑ |\n|---|---:|---:|---:|\n"
        s += "".join(
            f"| {label.lower().replace('pipnet', 'PIPNet')} | {n}% | {f}% | {u}% |\n"
            for label, n, f, u in summary
        )
        s += (
            f"\nHaar found {fields['haarRecall']}% of annotated eyes. eye boxes made from the heatmap net's "
            f"predicted contours found {fields['netRecall']}%. on the CEW holdout, the eye-state rule scored "
            f"{fields['CEWBalanced']}% balanced accuracy on the supplied crops.\n"
        )
        updated = re.sub(r"(?s)(<!-- results -->).*?(<!-- /results -->)", rf"\g<1>\n{s}\n\g<2>", readme)
        if updated != readme:
            p.write_text(updated)
    if a.site:
        dest = here.parents[1] / "web" / "lib" / "facial-landmarks" / "model.json"
        dump(
            {
                "earThreshold": cew["threshold"],
                "landmarks": loc,
                "eyes": eyes,
                "cewBalanced": cew["crops"]["balanced"],
            },
            dest,
        )


if __name__ == "__main__":
    main()
