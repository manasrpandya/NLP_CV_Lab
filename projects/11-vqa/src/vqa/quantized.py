import argparse
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from labcore import dump, load
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPTokenizerFast

from .clip import batches
from .data import open_image, read_split
from .metrics import summarize

repo = "Xenova/clip-vit-base-patch32"
revision = "6b7c523703ae26e39be4b03774966f8571c7f523"


def session(path):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.inter_op_num_threads = 1
    opt.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opt, providers=["CPUExecutionProvider"])


class OnnxEncoder:
    def __init__(self):
        vp, tp = [
            hf_hub_download(repo, f"onnx/{kind}_model_quantized.onnx", revision=revision)
            for kind in ("vision", "text")
        ]
        self.v_session, self.t_session = session(vp), session(tp)
        self.proc = CLIPImageProcessor.from_pretrained(repo, revision=revision)
        self.tok = CLIPTokenizerFast.from_pretrained(repo, revision=revision)
        self.bytes = sum(Path(p).stat().st_size for p in (vp, tp))

    def pixels(self, ims):
        return torch.from_numpy(self.proc(ims, return_tensors="np")["pixel_values"])

    def vision(self, x):
        return torch.from_numpy(self.v_session.run(None, {"pixel_values": x.numpy()})[0])

    def text(self, qs):
        q = self.tok(qs, padding=True, truncation=True, max_length=77, return_tensors="np")["input_ids"]
        return torch.from_numpy(self.t_session.run(None, {"input_ids": q})[0])


class QuantizedQA:
    def __init__(self, exported):
        self.enc = OnnxEncoder()
        self.head = session(exported / "head.onnx")
        self.labels = load(exported / "labels.json")
        self.bytes = self.enc.bytes + (exported / "head.onnx").stat().st_size

    def __call__(self, images, qs):
        im = self.enc.vision(self.enc.pixels(images)).numpy()
        tx = self.enc.text(qs).numpy()
        logits = self.head.run(None, {"image": im, "text": tx})[0]
        return [self.labels[i] for i in logits.argmax(-1)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--run", type=Path, default=Path("runs"))
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--exported", type=Path)
    args = p.parse_args()
    rows = read_split(args.data, "test")
    mdl = QuantizedQA(args.exported or args.run / "onnx")
    pred = []
    for group in tqdm(batches(rows, args.bs), total=(len(rows) + args.bs - 1) // args.bs):
        pred.extend(mdl([open_image(args.data, r) for r in group], [r["question"] for r in group]))
    times = []
    for i, r in enumerate(rows[:37]):
        im = open_image(args.data, r)
        start = perf_counter()
        mdl([im], [r["question"]])
        if i >= 5:
            times.append((perf_counter() - start) * 1000)
    ans = load(args.run / "clip-preds.json")["test"]
    if ans["ids"] != [r["id"] for r in rows]:
        raise ValueError("reference predictions belong to a different sample")
    dump(
        {
            "model": "clip_onnx_q8",
            "test": summarize(rows, pred),
            "pytorch_agreement": float(np.mean(np.equal(pred, ans["answers"]))),
            "onnx_bytes": mdl.bytes,
            "cpu": platform.processor() or platform.machine(),
            "head": "q8-matched" if args.exported else "pytorch-embeddings",
            "latency_ms": {
                "n": len(times),
                "p50": float(np.median(times)),
                "p90": float(np.quantile(times, 0.9)),
            },
        },
        args.run / "quantized.json",
    )


if __name__ == "__main__":
    main()
