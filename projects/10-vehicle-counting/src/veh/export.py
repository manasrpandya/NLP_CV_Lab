import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from huggingface_hub import HfApi
from labcore import dump
from scipy.optimize import linear_sum_assignment
from torch import nn

from veh.data import classes, frame_ids, img_path, test
from veh.detector import base_model, model, pixels, side

repo = "manasrpandya/traffic-det-onnx"


class Detector(nn.Module):
    def __init__(self, mdl):
        super().__init__()
        self.mdl = mdl

    def forward(self, pixel_values):
        out = self.mdl(pixel_values)
        return out.logits, out.pred_boxes


def export(args):
    torch.set_num_threads(2)
    mdl = model(False).eval()
    mdl.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    wrapper = Detector(mdl).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            torch.zeros(1, 3, side, side),
            path,
            opset_version=17,
            dynamo=False,
            input_names=["pixel_values"],
            output_names=["logits", "pred_boxes"],
        )
    onnx.checker.check_model(path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    errors, times = [], []
    for seq in test:
        ns = frame_ids(args.root, seq)
        for n in (ns[0], ns[len(ns) // 2]):
            x = pixels(cv2.imread(str(img_path(args.root, seq, n))))[None]
            with torch.inference_mode():
                ref = [o.numpy() for o in wrapper(torch.from_numpy(x))]
            sess.run(None, {"pixel_values": x})
            t0 = perf_counter()
            got = sess.run(None, {"pixel_values": x})
            times.append((perf_counter() - t0) * 1000)
            # near-tied top-k queries can swap order across runtimes
            costs = [np.abs(a[0, :, None] - b[0, None, :]).max(axis=-1) for a, b in zip(ref, got)]
            i, j = linear_sum_assignment(costs[0] + costs[1])
            errors.append([float(cost[i, j].max()) for cost in costs])
    max_err = np.max(errors, axis=0)
    if not np.all(max_err < 0.003):
        raise RuntimeError(f"ONNX parity failed: {max_err}")
    dump(
        {
            "shape": [1, 3, side, side],
            "bytes": path.stat().st_size,
            "opset": 17,
            "samples": len(errors),
            "max_abs_error": max_err.tolist(),
            "cpu_median_ms": float(np.median(times)),
        },
        args.metrics,
    )
    if args.push:
        card = f"""---
license: apache-2.0
base_model: {base_model}
datasets:
- kalyan1729/trafficmanagementdataset
pipeline_tag: object-detection
tags:
- onnx
- traffic
---

# traffic detector

RT-DETR R18 fine-tuned on a sequence subset of UA-DETRAC for the NLP & CV lab.
The four logit columns are {", ".join(classes)}. The truck column uses the dataset's broader
`others` category as a proxy.

Supply RGB float32 in [0, 1], resized directly to {side} × {side}, in NCHW layout. The model
returns logits (apply sigmoid) and normalized centre-x, centre-y, width, height boxes.
Tracking and line crossings are handled by the demo.

[demo](https://nlp-cv-lab.vercel.app/p/vehicle-counting) ·
[training and evaluation](https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/10-vehicle-counting)
"""
        api = HfApi()
        api.create_repo(repo, exist_ok=True)
        api.upload_file(path_or_fileobj=path, path_in_repo="onnx/model.onnx", repo_id=repo)
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--ckpt", type=Path, default=Path("runs/best.pt"))
    cli.add_argument("--out", type=Path, default=Path("runs/export"))
    cli.add_argument("--metrics", type=Path, default=Path("results/onnx.json"))
    cli.add_argument("--push", action="store_true")
    export(cli.parse_args())
