import argparse
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from labcore import dump, load, parity

from qa import data, metrics, reader


def to_onnx(src, out, opset=17):
    # optimum export, then move files into the layout transformers.js reads (onnx/model*.onnx)
    from optimum.exporters.onnx import main_export

    out = Path(out)
    tmp = out / "_tmp"
    main_export(str(src), output=tmp, task="question-answering", opset=opset, do_validation=False)
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    for f in tmp.iterdir():
        dst = out / "onnx" / f.name if f.suffix == ".onnx" else out / f.name
        shutil.move(str(f), dst)
    tmp.rmdir()
    return out / "onnx" / "model.onnx"


def quantize(p):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    q = p.with_name("model_quantized.onnx")
    quantize_dynamic(p, q, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"])
    return q


def to_fp16(p):
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    q = p.with_name("model_fp16.onnx")
    onnx.save(convert_float_to_float16(onnx.load(p), keep_io_types=True), q)
    return q


class ort_qa:
    # onnx session with the same call signature as the torch model, so reader.logits can drive it
    def __init__(self, p, threads=4):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.s = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        self.names = {i.name for i in self.s.get_inputs()}

    def __call__(self, input_ids, attention_mask):
        f = {"input_ids": input_ids.numpy(), "attention_mask": attention_mask.numpy()}
        s, e = self.s.run(None, {k: v for k, v in f.items() if k in self.names})
        return SimpleNamespace(start_logits=torch.from_numpy(s), end_logits=torch.from_numpy(e))


def toy_feeds(tok):
    fs = reader.featurize(
        tok,
        ["who wrote the report?", "when was it finished"],
        ["The report was written by Ana in May 2021 and reviewed by Tom.", "It was finished in May."],
    )
    ids, am = reader.collate(fs, tok.pad_token_id)
    return ids, am


def card(res, m, thr):
    r = res["test_int8"]
    mb = res["parity"]["int8"]["mb"]
    hub = "https://huggingface.co/manasrpandya/squad2-qa"
    return f"""---
license: mit
datasets: [rajpurkar/squad_v2]
language: [en]
pipeline_tag: question-answering
library_name: transformers.js
tags: [onnx, question-answering, squad_v2, extractive]
---

# squad2-qa-onnx

MiniLMv2-L12-H384 (distilled from RoBERTa-large) fine-tuned on SQuAD 2.0 with knowledge distillation from
[deepset/roberta-large-squad2](https://huggingface.co/deepset/roberta-large-squad2), exported to ONNX for
transformers.js. `onnx/model_quantized.onnx` is int8 ({mb:.0f} mb), `onnx/model_fp16.onnx` is for webgpu,
`onnx/model.onnx` is fp32. pytorch weights: [squad2-qa-student]({hub}-student).

SQuAD 2.0 dev (half held out from tuning, int8 model): EM {r["tuned"]["em"]:.1f}, F1 {r["tuned"]["f1"]:.1f},
HasAns F1 {r["tuned"]["has_f1"]:.1f}, NoAns accuracy {r["tuned"]["no_acc"]:.1f}.

the model outputs start / end logits. an answer is the span with the best start + end score, and the
question is treated as unanswerable when that score does not beat the null score (cls start + cls end)
by more than `thr` in `calib.json`, which also holds the coefficients that turn scores into probabilities.
live demo: https://nlp-cv-lab.vercel.app/p/question-answering,
code: https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/04-question-answering
"""


def student_card(m):
    t = m["student"]["tuned"]
    return f"""---
license: mit
datasets: [rajpurkar/squad_v2]
language: [en]
pipeline_tag: question-answering
library_name: transformers
base_model: nreimers/MiniLMv2-L12-H384-distilled-from-RoBERTa-Large
tags: [question-answering, squad_v2, extractive, distillation]
---

# squad2-qa-student

pytorch weights of a MiniLMv2-L12-H384 reader fine-tuned on SQuAD 2.0 for 2 epochs with knowledge distillation
from [deepset/roberta-large-squad2](https://huggingface.co/deepset/roberta-large-squad2) (alpha 0.5, T 2).

SQuAD 2.0 dev, on the half not used to tune the null threshold ({m["student"]["thr"]:.2f}): EM {t["em"]:.1f},
F1 {t["f1"]:.1f}, HasAns F1 {t["has_f1"]:.1f}, NoAns accuracy {t["no_acc"]:.1f}.

onnx / transformers.js version: [squad2-qa-onnx](https://huggingface.co/manasrpandya/squad2-qa-onnx).
code: https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/04-question-answering
"""


def push_student(src, repo="manasrpandya/squad2-qa-student"):
    from huggingface_hub import HfApi

    (Path(src) / "README.md").write_text(student_card(load("results/metrics.json")))
    api = HfApi()
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=src, commit_message="student weights")


def push(out, repo="manasrpandya/squad2-qa-onnx"):
    from huggingface_hub import HfApi

    m = load("results/metrics.json")
    res = load("results/onnx.json")
    out = Path(out)
    (out / "README.md").write_text(card(res, m, m["student"]["thr"]))
    calib = load("results/calib.json") if Path("results/calib.json").exists() else {}
    dump(calib, out / "calib.json")
    api = HfApi()
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=out, commit_message="onnx export")


def main():
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="ckpt/student")
    ap.add_argument("--out", default="runs/onnx")
    ap.add_argument("--push", action="store_true", help="only push an existing export to the hub")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    if a.push:
        push_student(a.src)
        return push(a.out)

    tok = AutoTokenizer.from_pretrained(a.src)
    mdl = AutoModelForQuestionAnswering.from_pretrained(a.src).eval()
    p = to_onnx(a.src, a.out)
    tok.save_pretrained(a.out)
    pq, ph = quantize(p), to_fp16(p)

    ids, am = toy_feeds(tok)
    with torch.no_grad():
        r = mdl(input_ids=ids, attention_mask=am)
    ref = [r.start_logits.numpy(), r.end_logits.numpy()]
    f = {"input_ids": ids.numpy(), "attention_mask": am.numpy()}
    res = {"parity": {}}
    for k, q, tol in [("fp32", p, 1e-3), ("fp16", ph, 5e-2), ("int8", pq, 1.5)]:
        ok, errs = parity(ref, q, f, atol=tol)
        res["parity"][k] = {"ok": bool(ok), "max_abs_err": max(errs), "mb": q.stat().st_size / 2**20}
        print(k, ok, errs, f"{q.stat().st_size / 2**20:.1f} mb", flush=True)

    if not a.no_eval:
        # f1 on the held-out dev half with the torch model's threshold, for fp32 and int8 onnx
        m = load("results/metrics.json")["student"]
        dev = data.load_squad("validation")
        test = data.halves(dev)[1]
        g = [e["answers"] for e in test]
        res["torch_f1"] = m["tuned"]["f1"]
        for k, q in [("fp32", p), ("int8", pq)]:
            sess = ort_qa(q)
            r = reader.predict(sess, tok, test, bs=32, dev="cpu")
            b, d = [x["best"] for x in r], reader.diff(r)
            s = metrics.summary(metrics.pick(b, d, m["thr"]), g)
            res[f"test_{k}"] = s
            print(k, s, flush=True)
    dump(res, "results/onnx.json")


if __name__ == "__main__":
    main()
