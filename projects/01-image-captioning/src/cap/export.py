import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import HfApi
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast, ViTImageProcessor

from cap.model import decode, load_model


class Encoder(nn.Module):
    def __init__(self, mdl):
        super().__init__()
        self.enc = mdl.encoder

    def forward(self, x):
        return self.enc(x).last_hidden_state


class Decoder(nn.Module):
    def __init__(self, mdl):
        super().__init__()
        self.net = mdl.decoder.transformer
        self.head = mdl.decoder.lm_head
        self.heads = mdl.config.decoder.n_head

    @staticmethod
    def project(layer, x):
        return F.linear(x, layer.weight.T, layer.bias)

    def attention(self, q, k, v, proj, causal=False):
        def split(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        score = split(q) @ split(k).transpose(-1, -2)
        score = score / (self.net.embed_dim // self.heads) ** 0.5
        if causal:
            pos = torch.arange(q.shape[1], device=q.device)
            score = score.masked_fill(pos[:, None] < pos[None, :], -1e4)
        a = score.softmax(-1)
        x = (a @ split(v)).transpose(1, 2).flatten(2)
        return self.project(proj, x), a

    def forward(self, ids, enc):
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.net.wte(ids) + self.net.wpe(pos)
        for block in self.net.h:
            q, k, v = self.project(block.attn.c_attn, block.ln_1(x)).chunk(3, -1)
            y, _ = self.attention(q, k, v, block.attn.c_proj, causal=True)
            x = x + y
            cross = block.crossattention
            q = self.project(cross.q_attn, block.ln_cross_attn(x))
            k, v = self.project(cross.c_attn, enc).chunk(2, -1)
            y, a = self.attention(q, k, v, cross.c_proj)
            x = x + y
            inner = block.mlp.act(self.project(block.mlp.c_fc, block.ln_2(x)))
            x = x + self.project(block.mlp.c_proj, inner)
        return self.head(self.net.ln_f(x)), a.mean(1)[:, :, 1:]


def export(model, out, repo):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    mdl = load_model(model, "vit", "cpu")
    enc, dec = Encoder(mdl).eval(), Decoder(mdl).eval()
    onnx = out / "onnx"
    onnx.mkdir(parents=True, exist_ok=True)
    enc_p, dec_p = onnx / "encoder_model.onnx", onnx / "decoder_model_merged.onnx"
    x = torch.randn(1, 3, 224, 224)
    ids = torch.tensor([[1, 4, 5]])
    with torch.inference_mode():
        f = enc(x)
        torch.onnx.export(
            enc,
            (x,),
            enc_p,
            dynamo=False,
            opset_version=17,
            input_names=["pixel_values"],
            output_names=["last_hidden_state"],
            dynamic_axes={"pixel_values": {0: "batch"}, "last_hidden_state": {0: "batch"}},
        )
        torch.onnx.export(
            dec,
            (ids, f),
            dec_p,
            dynamo=False,
            opset_version=17,
            input_names=["input_ids", "encoder_hidden_states"],
            output_names=["logits", "cross_attention"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "time"},
                "encoder_hidden_states": {0: "batch"},
                "logits": {0: "batch", 1: "time"},
                "cross_attention": {0: "batch", 1: "time"},
            },
        )
    mdl.config.decoder.use_cache = False
    mdl.generation_config.use_cache = False
    mdl.generation_config.no_repeat_ngram_size = 3
    mdl.config.save_pretrained(out)
    mdl.generation_config.save_pretrained(out)
    ViTImageProcessor(
        do_resize=True,
        size={"width": 224, "height": 224},
        resample=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    ).save_pretrained(out)
    words = json.loads((model / "words.json").read_text())
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token=words[0], bos_token=words[1], eos_token=words[2], unk_token=words[3]
    ).save_pretrained(out)
    (out / "words.json").write_text(json.dumps(words))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    ort_enc, ort_dec = [
        ort.InferenceSession(p, sess_options=opts, providers=["CPUExecutionProvider"]) for p in [enc_p, dec_p]
    ]
    cases = []
    with torch.inference_mode():
        for batch, length in [(1, 1), (2, 7), (3, 19)]:
            x = torch.randn(batch, 3, 224, 224)
            ids = torch.randint(4, len(words), (batch, length))
            ids[:, 0] = 1
            f = enc(x)
            logits, a = decode(mdl, f, ids, maps=True)
            fx = ort_enc.run(None, {"pixel_values": x.numpy()})[0]
            got, heat = ort_dec.run(None, {"input_ids": ids.numpy(), "encoder_hidden_states": fx})
            cases.append(
                {
                    "batch": batch,
                    "length": length,
                    "encoder_max_abs": float(np.abs(f.numpy() - fx).max()),
                    "logits_max_abs": float(np.abs(logits.numpy() - got).max()),
                    "attention_max_abs": float(np.abs(a.numpy() - heat).max()),
                    "same_argmax": bool((logits.numpy().argmax(-1) == got.argmax(-1)).all()),
                }
            )
    if any(not c["same_argmax"] or c["logits_max_abs"] > 0.002 for c in cases):
        raise ValueError(f"ONNX parity failed: {cases}")
    stats = {"encoder_bytes": enc_p.stat().st_size, "decoder_bytes": dec_p.stat().st_size, "cases": cases}
    (out / "parity.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
    (out / "README.md").write_text(
        "---\nlibrary_name: transformers.js\npipeline_tag: image-to-text\n---\n\n"
        "# flickr captioning\n\nfrozen ViT-tiny and a GPT-2 decoder trained on Flickr8k. "
        "the decoder returns logits and final-layer patch attention for each position.\n\n"
        "[project and evaluation](https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/01-image-captioning)\n"
    )
    if repo:
        api = HfApi()
        api.create_repo(repo, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=out, commit_message="upload caption graphs")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/onnx"))
    p.add_argument("--repo")
    args = p.parse_args()
    export(args.model, args.out, args.repo)


if __name__ == "__main__":
    main()
