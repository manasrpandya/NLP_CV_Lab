import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from labcore import dump, load
from transformers import AutoImageProcessor

from har.constants import nframes
from har.data import frames
from har.extract import dino, dino_rev
from har.metrics import score

encoder_repo = "onnx-community/dinov2-small"
encoder_rev = "8b1f705a3a7f6f062f6bdd21986c1583d3ef105d"


def run(data, onnx, method):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    path = hf_hub_download(encoder_repo, "onnx/model_quantized.onnx", revision=encoder_rev)
    encoder = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    head = ort.InferenceSession(str(onnx / f"{method}.onnx"), so, providers=["CPUExecutionProvider"])
    proc = AutoImageProcessor.from_pretrained(dino, revision=dino_rev, use_fast=False)
    fold = [r for r in load(data / "manifest.json") if r["split"] == "test"]

    def classify(x):
        x = proc(images=x, return_tensors="np").pixel_values
        (feats,) = encoder.run(["last_hidden_state"], {"pixel_values": x})
        (logits,) = head.run(["logits"], {"features": np.ascontiguousarray(feats[None, :, 0, :])})
        return logits[0]

    classify(frames(data / fold[0]["path"], nframes))
    vals, logits = [], []
    for i, r in enumerate(fold, 1):
        ims = frames(data / r["path"], nframes)
        t = perf_counter()
        logits.append(classify(ims))
        vals.append(1e3 * (perf_counter() - t))
        if i % 40 == 0:
            print(f"quantized encoder: {i}/{len(fold)}", flush=True)
    return {"method": method, **score(np.stack(logits), np.array([r["y"] for r in fold]), np.median(vals))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--onnx", type=Path, default=Path("runs/onnx"))
    p.add_argument("--trained", type=Path, default=Path("runs/trained/summary.json"))
    p.add_argument("--out", type=Path, default=Path("runs/browser.json"))
    args = p.parse_args()
    dump(run(args.data, args.onnx, load(args.trained)["best"]), args.out)


if __name__ == "__main__":
    main()
