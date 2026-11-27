import argparse
import json
import shutil
from pathlib import Path

import onnx
import torch
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.exporters.onnx.base import ConfigBehavior
from optimum.exporters.onnx.convert import onnx_export_from_model
from optimum.exporters.onnx.model_configs import MarianOnnxConfig
from optimum.onnx import merge_decoders
from transformers import AutoModelForSeq2SeqLM

browser_base = "Xenova/opus-mt-en-hi"


class AttentionConfig(MarianOnnxConfig):
    @property
    def values_override(self):
        values = super().values_override or {}
        return {**values, "output_attentions": self._behavior == ConfigBehavior.DECODER}

    @property
    def outputs(self):
        outputs = super().outputs
        if self._behavior == ConfigBehavior.DECODER:
            for i in range(self._config.decoder_layers):
                outputs[f"cross_attentions.{i}"] = {
                    0: "batch_size",
                    2: "decoder_sequence_length",
                    3: "encoder_sequence_length",
                }
        return outputs


def export(src, out, tokenizer_json=None):
    tok = Path(tokenizer_json or hf_hub_download(browser_base, "tokenizer.json"))
    with tok.open(encoding="utf-8") as f:
        json.load(f)
    torch.set_num_threads(3)
    staged = out.parent / "fp32"
    mdl = AutoModelForSeq2SeqLM.from_pretrained(src, attn_implementation="eager")
    base = AttentionConfig(mdl.config, task="text2text-generation", use_past=True)
    configs = {
        "encoder_model": base.with_behavior("encoder"),
        "decoder_model": base.with_behavior("decoder", use_past=True, use_past_in_inputs=False),
        "decoder_with_past_model": base.with_behavior("decoder", use_past=True, use_past_in_inputs=True),
    }
    onnx_export_from_model(
        mdl,
        staged,
        task="text2text-generation-with-past",
        custom_onnx_configs=configs,
        opset=18,
        do_validation=True,
        no_post_process=True,
    )
    onnx_dir = out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    for name in ("encoder_model", "decoder_model", "decoder_with_past_model"):
        graph = staged / f"{name}.onnx"
        dest = staged / f"{name}_quantized.onnx"
        quantize_dynamic(graph, dest, weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gather"])
        onnx.checker.check_model(dest)
    shutil.copy(staged / "encoder_model_quantized.onnx", onnx_dir)
    merged = onnx_dir / "decoder_model_merged_quantized.onnx"
    merge_decoders(
        staged / "decoder_model_quantized.onnx",
        staged / "decoder_with_past_model_quantized.onnx",
        save_path=merged,
        strict=False,
    )
    onnx.checker.check_model(merged)
    for f in src.iterdir():
        if f.suffix in (".json", ".spm"):
            shutil.copy(f, out / f.name)
    shutil.copy(tok, out / "tokenizer.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("runs/tuned/best"))
    ap.add_argument("--out", type=Path, default=Path("runs/export/hub"))
    ap.add_argument("--tokenizer-json", type=Path)
    args = ap.parse_args()
    export(args.src, args.out, args.tokenizer_json)


if __name__ == "__main__":
    main()
