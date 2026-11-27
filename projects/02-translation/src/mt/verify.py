import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from labcore import dump
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from mt.data import read
from mt.eval import metrics, take


class OrtMarian:
    def __init__(self, root, model, threads):
        self.tok = AutoTokenizer.from_pretrained(model)
        root = root / "onnx"
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        ep = ["CPUExecutionProvider"]
        self.enc = ort.InferenceSession(root / "encoder_model_quantized.onnx", opt, providers=ep)
        self.dec = ort.InferenceSession(root / "decoder_model_merged_quantized.onnx", opt, providers=ep)
        self.past = [x for x in self.dec.get_inputs() if x.name.startswith("past_key_values.")]
        self.outputs = [x.name for x in self.dec.get_outputs()]
        self.last = [x for x in self.outputs if x.startswith("cross_attentions.")][-1]

    def input(self, src):
        return dict(self.tok(src, padding=True, return_tensors="np"))

    def start(self, xx, token):
        h = self.enc.run(None, xx)[0]
        state = {
            "encoder_hidden_states": h,
            "encoder_attention_mask": xx["attention_mask"],
            "input_ids": token,
            "use_cache_branch": np.array([False]),
        }
        for item in self.past:
            shape = [len(token), item.shape[1], 0, item.shape[3]]
            state[item.name] = np.zeros(shape, dtype=np.float32)
        return state

    def advance(self, state):
        out = dict(zip(self.outputs, self.dec.run(None, state), strict=True))
        state["use_cache_branch"][:] = True
        for item in self.past:
            cur = out[item.name.replace("past_key_values.", "present.", 1)]
            if cur.size:
                state[item.name] = cur
        return out["logits"], out[self.last]

    def generate(self, state, max_tokens=112):
        ids = []
        ended = np.zeros(len(state["input_ids"]), dtype=bool)
        for _ in range(max_tokens):
            logits, a = self.advance(state)
            assert a.shape[-1] == state["encoder_attention_mask"].shape[-1]
            assert np.isfinite(a).all()
            logits[:, -1, self.tok.pad_token_id] = -np.inf
            token = logits[:, -1].argmax(-1)
            token[ended] = self.tok.eos_token_id
            ids.append(token)
            ended |= token == self.tok.eos_token_id
            if ended.all():
                break
            state["input_ids"] = token[:, None]
        return self.tok.batch_decode(np.stack(ids, axis=1), skip_special_tokens=True)


@torch.inference_mode()
def verify(graphs, checkpoint, rows, n, batch):
    torch.set_num_threads(2)
    ort_run = OrtMarian(graphs, checkpoint, 2)
    torch_mdl = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, attn_implementation="eager").eval()
    ref, pt, q8 = [], [], []
    top, error = [], []
    pairs = take(rows, n)
    for i in range(0, len(pairs), batch):
        src, tgt = map(list, zip(*pairs[i : i + batch], strict=True))
        xx = ort_run.input(src)
        xt = {k: torch.from_numpy(v) for k, v in xx.items()}
        first = np.full((len(src), 1), torch_mdl.config.decoder_start_token_id, dtype=np.int64)
        out = torch_mdl(**xt, decoder_input_ids=torch.from_numpy(first), output_attentions=True)
        logits, attention = ort_run.advance(ort_run.start(xx, first))
        top.extend((logits.argmax(-1) == out.logits.numpy().argmax(-1)).flatten().tolist())
        error.extend(np.abs(attention - out.cross_attentions[-1].numpy()).mean((1, 2, 3)).tolist())
        pt.extend(
            ort_run.tok.batch_decode(
                torch_mdl.generate(**xt, num_beams=1, max_new_tokens=112), skip_special_tokens=True
            )
        )
        q8.extend(ort_run.generate(ort_run.start(xx, first)))
        ref.extend(tgt)
    return {
        "n": len(pairs),
        "first_token_top1": sum(top) / len(top),
        "first_token_attention_mae": float(np.mean(error)),
        "exact_match": sum(a == b for a, b in zip(pt, q8, strict=True)) / len(pt),
        "torch_greedy": metrics(pt, ref)[0],
        "onnx_greedy": metrics(q8, ref)[0],
        "graph_bytes": sum(p.stat().st_size for p in (graphs / "onnx").glob("*.onnx")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=Path, default=Path("runs/export/hub"))
    ap.add_argument("--checkpoint", type=Path, default=Path("runs/tuned/best"))
    ap.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("results/onnx.json"))
    args = ap.parse_args()
    result = verify(args.graphs, args.checkpoint, read(args.data), args.n, args.batch)
    dump(result, args.out)
    print(result)


if __name__ == "__main__":
    main()
