import argparse
from collections import Counter
from pathlib import Path

from labcore import dump, load

from veh.data import classes, frame_ids, read_xml, test, train, valid
from veh.evaluate import methods

names = {"motion": "MOG2 + blobs", "coco": "COCO RT-DETR", "tuned": "Traffic RT-DETR"}


def data_stats(root, result):
    stats = {}
    for name, ids in (("Training", train), ("Validation", valid), ("Test", test)):
        freq = Counter()
        n = 0
        for seq in ids:
            labels, _, _ = read_xml(root / str(seq) / "labels.xml")
            frames = frame_ids(root, seq)
            if name == "Test":
                cfg = result["protocol"]
                frames = [i for i in frames if (i - cfg["start"]) % cfg["stride"] == 0]
            for frame in frames:
                freq.update(o["cls"] for o in labels[frame])
            n += len(frames)
        stats[name.lower()] = {
            "ids": ids,
            "frames": n,
            "boxes": {name: freq[i] for i, name in enumerate(classes)},
        }
    return stats


def write_table(path, cols, head, rows):
    body = [" & ".join(map(str, row)) + r" \\" for row in rows]
    path.write_text(
        "\n".join(
            [
                r"\begin{tabular}{" + cols + "}",
                r"\toprule",
                " & ".join(head) + r" \\",
                r"\midrule",
                *body,
                r"\bottomrule",
                r"\end{tabular}",
                "",
            ]
        )
    )


def tables(args):
    res = load(args.results / "eval.json")
    training = load(args.training)
    stats = data_stats(args.root, res)
    dump(stats, args.results / "data.json")
    dump(training, args.results / "train.json")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_table(
        out / "data.tex",
        "lrrrrrr",
        ["Split", "Clips", "Frames", "Car", "Bus", "Truck*", "Van"],
        [[name.title(), len(d["ids"]), d["frames"], *d["boxes"].values()] for name, d in stats.items()],
    )
    write_table(
        out / "ap.tex",
        "lrrrrrr",
        ["Detector", "Car", "Bus", "Truck*", "Van", "Mean 50", "Mean 50:95"],
        [
            [
                names[key],
                *[f"{a[c]['ap50']:.3f} / {a[c]['ap']:.3f}" for c in classes],
                f"{a['macro']['ap50']:.3f}",
                f"{a['macro']['ap']:.3f}",
            ]
            for key in methods
            for a in (res["detectors"][key]["ap"],)
        ],
    )
    write_table(
        out / "counts.tex",
        "llrrrrr",
        [
            "Sequence",
            "Detector",
            "Truth",
            "Pred.",
            "Abs. err.",
            "Pct. err.",
            "ID sw.",
        ],
        [
            [
                seq,
                names[key],
                row["ref_total"],
                m["total"],
                m["ae"],
                f"{100 * m['ape']:.1f}",
                m["switches"],
            ]
            for seq, row in res["sequences"].items()
            for key in methods
            for m in (row["methods"][key],)
        ],
    )
    write_table(
        out / "summary.tex",
        "lrrrr",
        [
            "Detector",
            "Total MAE",
            "Total MAPE (\\%)",
            "Bin MAE",
            "ID switches",
        ],
        [
            [
                names[k],
                f"{d['count_mae']:.2f}",
                f"{100 * d['count_mape']:.1f}",
                f"{d['bin_mae']:.2f}",
                d["switches"],
            ]
            for k in methods
            for d in (res["detectors"][k],)
        ],
    )
    write_table(
        out / "direction.tex",
        "lrrrrrrrr",
        [
            "Sequence",
            "Car $+$",
            "Car $-$",
            "Bus $+$",
            "Bus $-$",
            "Truck* $+$",
            "Truck* $-$",
            "Van $+$",
            "Van $-$",
        ],
        [
            [
                seq,
                *[f"{p[i][d]}/{r[i][d]}" for i in range(len(classes)) for d in (1, 0)],
            ]
            for seq, row in res["sequences"].items()
            for p, r in [(row["methods"]["tuned"]["counts"], row["ref"])]
        ],
    )
    write_table(
        out / "cost.tex",
        "lr",
        ["Detector", "Milliseconds per frame"],
        [[names[k], f"{res['detectors'][k]['ms_per_frame']:.1f}"] for k in methods],
    )
    onnx = load(args.results / "onnx.json")
    write_table(
        out / "export.tex",
        "lr",
        ["ONNX check", "Result"],
        [
            ["File size (MB)", f"{onnx['bytes'] / 1e6:.2f}"],
            ["Parity frames", onnx["samples"]],
            ["Maximum logit difference", f"{onnx['max_abs_error'][0]:.6f}"],
            ["Maximum box coordinate difference", f"{onnx['max_abs_error'][1]:.6f}"],
            ["CPU median (ms)", f"{onnx['cpu_median_ms']:.1f}"],
        ],
    )
    md = [
        "| detector | mAP50 | mAP50:95 | count MAE | count MAPE | id switches |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    web = {"methods": {}, "sequences": {}}
    for k in methods:
        d = res["detectors"][k]
        macro = d["ap"]["macro"]
        md.append(
            f"| {names[k].lower()} | {macro['ap50']:.3f} | {macro['ap']:.3f} | "
            f"{d['count_mae']:.2f} | {100 * d['count_mape']:.1f}% | {d['switches']} |"
        )
        web["methods"][k] = {
            "ap50": round(macro["ap50"], 4),
            "ap": round(macro["ap"], 4),
            "mae": d["count_mae"],
            "mape": d["count_mape"],
            "switches": d["switches"],
            "classes": {c: [round(d["ap"][c]["ap50"], 4), round(d["ap"][c]["ap"], 4)] for c in classes},
        }
    for seq, row in res["sequences"].items():
        web["sequences"][seq] = {
            "weather": row["weather"],
            "ref": row["ref_total"],
            "pred": {k: row["methods"][k]["total"] for k in methods},
        }
    if args.web:
        dump(web, args.web)
    print("\n".join(md))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--training", type=Path, default=Path("runs/train.json"))
    cli.add_argument("--out", type=Path, default=Path("report/tables"))
    cli.add_argument("--web", type=Path)
    tables(cli.parse_args())
