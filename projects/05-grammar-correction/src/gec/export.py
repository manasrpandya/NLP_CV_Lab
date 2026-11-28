import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from huggingface_hub import HfApi
from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.exporters.onnx import main_export
from optimum.onnx import merge_decoders

repos = {"detect": "gec-detector", "correct": "gec-corrector"}


def quantize(src, dst):
    quantize_dynamic(src, dst, weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gather"])
    onnx.checker.check_model(dst)


def export(task, src, out):
    out = Path(out)
    onnx_dir = out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    mode = "token-classification" if task == "detect" else "text2text-generation-with-past"
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        main_export(str(src), stage, task=mode, opset=17, atol=1e-4, do_validation=True, no_post_process=True)
        if task == "detect":
            quantize(stage / "model.onnx", onnx_dir / "model_quantized.onnx")
        else:
            for name in ("encoder_model", "decoder_model", "decoder_with_past_model"):
                quantize(stage / f"{name}.onnx", stage / f"{name}_quantized.onnx")
            shutil.copy(stage / "encoder_model_quantized.onnx", onnx_dir)
            merged = onnx_dir / "decoder_model_merged_quantized.onnx"
            merge_decoders(
                stage / "decoder_model_quantized.onnx",
                stage / "decoder_with_past_model_quantized.onnx",
                save_path=merged,
                strict=False,
            )
            onnx.checker.check_model(merged)
    for p in Path(src).iterdir():
        if p.is_file() and p.suffix in {".json", ".txt", ".model"}:
            shutil.copy(p, out)


def card(task, onnx_model):
    neural = task == "detect"
    base = "google/electra-small-discriminator" if neural else "Unbabel/gec-t5_small"
    tag = "token-classification" if neural else "text2text-generation"
    library = "transformers.js" if onnx_model else "transformers"
    usage = (
        "scores the first ELECTRA subword of each input token for a possible error. insertion labels mark "
        "the next token, or the last token for end insertions."
        if neural
        else "reads a sentence prefixed with `gec: ` and produces a corrected sentence."
    )
    fmt = (
        "8-bit ONNX graphs in the transformers.js layout."
        if onnx_model
        else "PyTorch safetensors checkpoint."
    )
    return f"""---
language: en
license: other
license_name: non-commercial-research
license_link: https://www.cl.cam.ac.uk/research/nl/bea2019st/
base_model: {base}
library_name: {library}
pipeline_tag: {tag}
---

# {repos[task]}{"-onnx" if onnx_model else ""}

{usage} {fmt}

fine-tuned on the Write & Improve ABC training split for non-commercial educational research.
the training dataset and its annotations are available separately from Cambridge English.
see the [lab report and code](https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/05-grammar-correction)
for the evaluation and the [demo](https://nlp-cv-lab.vercel.app/p/grammar-correction) for a browser example.
"""


def push(task, path, onnx_model):
    repo = "manasrpandya/" + repos[task] + ("-onnx" if onnx_model else "")
    path = Path(path)
    (path / "README.md").write_text(card(task, onnx_model), encoding="utf-8")
    api = HfApi()
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(
        repo_id=repo,
        folder_path=path,
        commit_message="publish lab model",
        ignore_patterns=["**/checkpoint-*", "**/*.tmp"],
    )
    print(repo, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(repos))
    ap.add_argument("--src")
    ap.add_argument("--out")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--upload-only", choices=["torch", "onnx"])
    args = ap.parse_args()
    torch.set_num_threads(2)
    src = args.src or f"runs/{args.task}"
    out = args.out or f"runs/{args.task}-onnx"
    if args.upload_only:
        return push(args.task, src if args.upload_only == "torch" else out, args.upload_only == "onnx")
    export(args.task, src, out)
    if args.push:
        push(args.task, out, True)


if __name__ == "__main__":
    main()
