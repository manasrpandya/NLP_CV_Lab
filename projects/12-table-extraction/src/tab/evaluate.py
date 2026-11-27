import argparse
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from labcore import dump, load
from PIL import Image

from .classic import detect
from .geometry import grid, iou
from .metrics import average_precision, read_table, teds, text_counts
from .model import Transformer
from .ocr import recognize


def eval_detection(data, backend):
    pages = load(data / "pages.json")
    gt = {name: [tuple(r["box"]) for r in rr] for name, rr in pages.items()}
    found, rows = {}, {}
    methods = {"morphology": detect, "transformer": lambda im: model(im, 0.01)}
    model = Transformer("detection", backend, data / "models")
    for method, run in methods.items():
        results, times = {}, []
        for name in pages:
            with Image.open(data / "pages" / name) as im:
                start = perf_counter()
                results[name] = run(im)
                times.append(1000 * (perf_counter() - start))
        found[method] = {name: [asdict(d) for d in regions] for name, regions in results.items()}
        rows[method] = {
            "ap50": average_precision(gt, results, 0.5),
            "ap75": average_precision(gt, results, 0.75),
            "median_ms": statistics.median(times),
            "predictions_at_demo_threshold": sum(d.score >= 0.65 for rr in results.values() for d in rr),
        }
    return {
        "backend": backend,
        "pages": len(pages),
        "tables": sum(map(len, gt.values())),
        "negative_pages": sum(not r for r in gt.values()),
        "rotated_tables": sum(r["label"] == "table rotated" for rr in pages.values() for r in rr),
        "metrics": rows,
        "examples": {name: {"truth": gt[name], **{m: r[name] for m, r in found.items()}} for name in gt},
    }


def eval_structure(data, backend):
    tables = load(data / "crops.json")
    model = Transformer("structure", backend, data / "models")
    tessdata = data / "tessdata"
    records = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, item in tables.items():
            with Image.open(data / "crops" / name) as im:
                start = perf_counter()
                regions = model(im, 0.5)
                simple = grid(regions, merge=False)
                merged = grid(regions)
                model_ms = 1000 * (perf_counter() - start)
                truth = read_table(item["html"])
                start = perf_counter()
                cells = list(
                    pool.map(lambda c: recognize(im, c, tessdata if tessdata.is_dir() else None), merged)
                )
                ocr_ms = 1000 * (perf_counter() - start)
            records[name] = {
                "row_idx": item["row_idx"],
                "teds_grid": teds(truth, simple),
                "teds_merged": teds(truth, merged),
                "truth_merges": sum(c.rows > 1 or c.cols > 1 for c in truth),
                "predicted_merges": sum(c.rows > 1 or c.cols > 1 for c in cells),
                "model_ms": model_ms,
                "ocr_ms": ocr_ms,
                **text_counts(truth, cells),
                "cells": [asdict(c) for c in cells],
            }
            print(name, f"{records[name]['teds_merged']:.3f}", flush=True)
    groups = {}
    for key, items in (
        ("all", list(records.values())),
        ("merged", [r for r in records.values() if r["truth_merges"]]),
        ("unmerged", [r for r in records.values() if not r["truth_merges"]]),
    ):
        if not items:
            continue
        sums = {k: sum(r[k] for r in items) for k in ("nonempty", "aligned", "correct")}
        groups[key] = {
            "tables": len(items),
            **{k: statistics.mean(r[k] for r in items) for k in ("teds_grid", "teds_merged")},
            **sums,
            "cell_accuracy": sums["correct"] / max(1, sums["nonempty"]),
            "aligned_cell_accuracy": sums["correct"] / max(1, sums["aligned"]),
        }
    return {
        "backend": backend,
        "metrics": groups,
        "median_model_ms": statistics.median(r["model_ms"] for r in records.values()),
        "median_ocr_ms": statistics.median(r["ocr_ms"] for r in records.values()),
        "examples": records,
    }


def parity(data, backend):
    result = {}
    for kind, folder, manifest, threshold in (
        ("detection", "pages", "pages.json", 0.65),
        ("structure", "crops", "crops.json", 0.5),
    ):
        reference = Transformer(kind, backend, data / "models")
        exported = Transformer(kind, "onnx", data / "models")
        rows = {}
        for name in list(load(data / manifest))[:8]:
            with Image.open(data / folder / name) as im:
                a, b = reference(im, threshold), exported(im, threshold)
            remaining = set(range(len(b)))
            overlaps = []
            for region in a:
                match = max(
                    ((iou(region.box, b[i].box), i) for i in remaining if b[i].label == region.label),
                    default=(0, -1),
                )
                if match[0] >= 0.5:
                    remaining.remove(match[1])
                    overlaps.append(match[0])
            rows[name] = {
                "torch": len(a),
                "onnx": len(b),
                "matched": len(overlaps),
                "mean_iou": statistics.mean(overlaps) if overlaps else None,
            }
        result[kind] = rows
    return {"reference_backend": backend, "samples": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("detection", "structure", "parity"))
    parser.add_argument("--backend", default="onnx", choices=("onnx", "cpu", "cuda"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.split == "parity" and args.backend == "onnx":
        parser.error("parity requires a torch reference backend")
    what = {"detection": eval_detection, "structure": eval_structure, "parity": parity}
    result = what[args.split](args.data, args.backend)
    suffix = "" if args.backend == "onnx" or args.split == "parity" else f"-{args.backend}"
    dump(result, args.out / f"{args.split}{suffix}.json")
    print(result.get("metrics", result), flush=True)


if __name__ == "__main__":
    main()
