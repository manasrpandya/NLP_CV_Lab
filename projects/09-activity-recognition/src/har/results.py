import argparse
from pathlib import Path

from labcore import dump, load

from har.constants import labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    p.add_argument("--site", type=Path)
    args = p.parse_args()
    res = load(args.runs / "trained/summary.json")
    refs = {}
    for key in ("clip", "videomae"):
        path = args.runs / f"references/{key}.json"
        if path.exists():
            run = load(path)
            res["methods"][key] = run["method"]
            refs[key] = run["hardware"]
            if run["frame_sweep"]:
                res["frame_sweep"][key] = run["frame_sweep"]
    res.update(labels=labels, reference_hardware=refs)
    parity = args.runs / "onnx/parity.json"
    if parity.exists():
        res["onnx"] = load(parity)
    browser = args.runs / "browser.json"
    if browser.exists():
        res["quantized_onnx"] = load(browser)
    dump(res, args.out)
    if args.site:
        keys = ("labels", "counts", "methods", "frame_sweep", "best")
        dump({k: res[k] for k in keys}, args.site)


if __name__ == "__main__":
    main()
