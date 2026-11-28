import argparse
import time
from pathlib import Path

import numpy as np
import torch
from labcore import dump

from qa import data, reader
from qa.export import ort_qa
from qa.runs import readers


def lat(fn, exs, warm=3):
    # median per-question latency in ms (one question, one passage, batch of 1)
    for e in exs[:warm]:
        fn([e])
    ts = []
    for e in exs:
        t0 = time.perf_counter()
        fn([e])
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def main():
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--onnx", default="runs/onnx/onnx")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    exs = data.load_squad("validation")[::150][: a.n]
    res = {"threads": a.threads, "n": len(exs)}
    for k, (p, _, pm) in readers.items():
        if k == "student-hard" or not (Path(p).exists() or "/" in p and not p.startswith("ckpt")):
            continue
        tok = AutoTokenizer.from_pretrained(p)
        mdl = AutoModelForQuestionAnswering.from_pretrained(p).eval()
        mb = sum(q.numel() * q.element_size() for q in mdl.parameters()) / 2**20
        res[k] = {
            "params_m": sum(q.numel() for q in mdl.parameters()) / 1e6,
            "mb": mb,
            "ms": lat(lambda b, t=tok, m=mdl: reader.predict(m, t, b, dev="cpu"), exs),
        }
        print(k, res[k], flush=True)
        del mdl
    tok = AutoTokenizer.from_pretrained("ckpt/student")
    for k, f in [("onnx-fp32", "model.onnx"), ("onnx-int8", "model_quantized.onnx")]:
        q = Path(a.onnx) / f
        s = ort_qa(q, a.threads)
        res[k] = {
            "mb": q.stat().st_size / 2**20,
            "ms": lat(lambda b, s=s: reader.predict(s, tok, b, dev="cpu"), exs),
        }
        print(k, res[k], flush=True)
    dump(res, "results/bench.json")


if __name__ == "__main__":
    main()
