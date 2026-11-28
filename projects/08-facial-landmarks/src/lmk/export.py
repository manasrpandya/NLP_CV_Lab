import argparse
from pathlib import Path

import numpy as np
import torch
from labcore import dump, parity

from lmk.data import here, root, size
from lmk.model import HeatmapNet


def export(mdl, p):
    torch.onnx.export(
        mdl.eval(),
        (torch.zeros(1, 3, size, size),),
        str(p),
        input_names=["pixels"],
        output_names=["heatmaps"],
        dynamic_axes={"pixels": {0: "batch"}, "heatmaps": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=here / "ckpt" / "best.pt")
    a = ap.parse_args()
    torch.set_num_threads(2)
    mdl = HeatmapNet()
    mdl.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    p = here / "ckpt" / "landmarks.onnx"
    export(mdl, p)
    with np.load(root / "test.npz") as b:
        x = b["ims"][[0, 30, 42, 65]].transpose(0, 3, 1, 2).astype(np.float32)
    with torch.inference_mode():
        ref = mdl(torch.from_numpy(x)).numpy()
    ok, diffs = parity([ref], p, {"pixels": x}, atol=3e-4)
    dump(
        dict(parity_ok=ok, max_abs_error=max(diffs), size_bytes=p.stat().st_size, opset=17),
        here / "results" / "onnx.json",
    )
    print("parity", ok, diffs, p.stat().st_size)
    if not ok:
        raise SystemExit("onnx parity failed")


if __name__ == "__main__":
    main()
