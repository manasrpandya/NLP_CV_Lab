import argparse
from pathlib import Path

import torch
from labcore import dump, parity

from mms.features import load_cache
from mms.model import Fusion

inputs = ["caption", "image", "tweet"]
outputs = ["text", "visual", "fused", "text_weight"]


def export(data, runs, results):
    torch.set_num_threads(2)
    mdl = Fusion().eval()
    mdl.load_state_dict(torch.load(runs / "gate.pt", map_location="cpu", weights_only=True))
    rows, xs = load_cache(data)
    test = [i for i, r in enumerate(rows) if r["split"] == "test"]
    path = runs / "fusion.onnx"
    out = []
    axes = {k: {0: "batch"} for k in inputs + outputs}
    for n in (1, 17):
        batch = tuple(x[test[:n]] for x in xs[:-1])
        with torch.no_grad():
            if n == 1:
                torch.onnx.export(
                    mdl,
                    batch,
                    path,
                    input_names=inputs,
                    output_names=outputs,
                    opset_version=17,
                    dynamic_axes=axes,
                    dynamo=False,
                )
            ref = [x.numpy() for x in mdl(*batch)]
        ok, err = parity(ref, path, {k: x.numpy() for k, x in zip(inputs, batch)}, atol=1e-5)
        if not ok:
            raise RuntimeError(f"ONNX mismatch: {err}")
        out.append({"batch": n, "max_abs_error": dict(zip(outputs, err))})
    dump({"bytes": path.stat().st_size, "opset": 17, "parity": out}, results / "onnx.json")
    print(path)


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "runs", "results"):
        ap.add_argument(f"--{k}", type=Path, default=Path(k))
    cfg = ap.parse_args()
    export(cfg.data, cfg.runs, cfg.results)


if __name__ == "__main__":
    main()
