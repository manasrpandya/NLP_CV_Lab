import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from labcore import dump
from optimum.onnxruntime import ORTModelForSeq2SeqLM

from gec.data import files, rows
from gec.models import detect_batch, generate, load_model

samples = [
    "She go to school every day.",
    "Yesterday, I bought a apple and two orange.",
    "I recieved your mesage yesterday.",
    "He don't know when the meeting start.",
    "The library opens at nine on Saturdays.",
]


def sizes(out):
    return sum(p.stat().st_size for p in (out / "onnx").glob("*.onnx"))


@torch.inference_mode()
def detector(out, checkpoint, corpus, session):
    tok, mdl = load_model(str(checkpoint), "detect", "cpu")
    mdl.eval()
    ort_mdl = ort.InferenceSession(
        out / "onnx/model_quantized.onnx", session, providers=["CPUExecutionProvider"]
    )
    keys = [x.name for x in ort_mdl.get_inputs()]
    inp = detect_batch(tok, corpus)
    mask = inp.pop("labels").numpy() != -100
    ref = mdl(**inp).logits.numpy()
    values = {k: inp[k].numpy() for k in keys}
    pred = ort_mdl.run(None, values)[0]
    one = tok(samples[0], return_tensors="np")
    ms = timing(lambda: ort_mdl.run(None, {k: one[k] for k in keys}))
    xp = torch.from_numpy(pred[mask]).softmax(-1)[:, 1].numpy()
    rp = torch.from_numpy(ref[mask]).softmax(-1)[:, 1].numpy()
    return {
        "sentences": len(corpus),
        "words": int(mask.sum()),
        "bytes": sizes(out),
        "word_label_agreement_05": float(np.mean((xp >= 0.5) == (rp >= 0.5))),
        "probability_mae": float(np.abs(xp - rp).mean()),
        "median_ms": ms,
    }


def timing(run, n=9):
    run()
    samples_ms = []
    for _ in range(n):
        before = time.perf_counter()
        run()
        samples_ms.append((time.perf_counter() - before) * 1000)
    return round(float(np.median(samples_ms)), 2)


def corrector(out, checkpoint, corpus, session):
    tok, mdl = load_model(str(checkpoint), "correct", "cpu")
    mdl.eval()
    q8 = ORTModelForSeq2SeqLM.from_pretrained(
        str(out), subfolder="onnx", use_merged=True, session_options=session
    )
    seq = [*samples, *(r.source for r in corpus)]
    ref, pred = [], []
    for start in range(0, len(seq), 8):
        x = seq[start : start + 8]
        ref.extend(generate(tok, mdl, x))
        pred.extend(generate(tok, q8, x))
    return {
        "sentences": len(seq),
        "bytes": sizes(out),
        "sentence_agreement": sum(x == y for x, y in zip(ref, pred, strict=True)) / len(seq),
        "median_ms": timing(lambda: generate(tok, q8, [samples[0]])),
        "examples": [
            {"source": x, "torch": y, "onnx": z}
            for x, y, z in zip(samples, ref[: len(samples)], pred[: len(samples)], strict=True)
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["detect", "correct"])
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()
    torch.set_num_threads(2)
    session = ort.SessionOptions()
    session.intra_op_num_threads = 2
    session.inter_op_num_threads = 1
    _, p = files()
    data = rows(p)
    corpus = data[:: max(len(data) // args.n, 1)][: args.n]
    task = args.task
    func = detector if task == "detect" else corrector
    result = func(Path(f"runs/{task}-onnx"), Path(f"runs/{task}"), corpus, session)
    dump(result, f"results/onnx_{task}.json")
    print(result)


if __name__ == "__main__":
    main()
