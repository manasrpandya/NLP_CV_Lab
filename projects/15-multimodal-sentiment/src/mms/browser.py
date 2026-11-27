import argparse
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from labcore import dump, load
from transformers import AutoTokenizer, CLIPImageProcessor

from mms.data import read_im, tweet_input
from mms.export import inputs, outputs
from mms.features import load_cache, savez
from mms.train import metrics

clip = "Xenova/clip-vit-base-patch32"
clip_rev = "6b7c523703ae26e39be4b03774966f8571c7f523"
tweet = "Xenova/twitter-roberta-base-sentiment-latest"
tweet_rev = "f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445"
encoders = {
    "caption": (clip, clip_rev, "text_model_quantized.onnx", "text_model_quantized.onnx", "text_embeds"),
    "image": (clip, clip_rev, "vision_model_quantized.onnx", "vision_model_quantized.onnx", "image_embeds"),
    "tweet": (tweet, tweet_rev, "model_quantized.onnx", "tweet.onnx", "logits"),
}


def session(p):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])


def quantized(rows, data, model_dir=None, batch=8):
    arrays = []
    for k, (repo, rev, filename, local_name, output) in encoders.items():
        path = (
            model_dir / local_name
            if model_dir is not None
            else hf_hub_download(repo, f"onnx/{filename}", revision=rev)
        )
        run = session(path)
        if k == "image":
            proc = CLIPImageProcessor.from_pretrained(repo, revision=rev)
        else:
            tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        blocks = []
        with ZipFile(data / "mvsa.zip") as archive:
            for start in range(0, len(rows), batch):
                r = rows[start : start + batch]
                if k == "image":
                    pics = [read_im(archive, p["image"]) for p in r]
                    x = proc(pics, return_tensors="np")
                else:
                    txt = [tweet_input(p["text"]) if k == "tweet" else p["text"] for p in r]
                    x = tok(
                        txt,
                        return_tensors="np",
                        padding=True,
                        truncation=True,
                        max_length=128 if k == "tweet" else 77,
                    )
                (z,) = run.run([output], {i.name: x[i.name] for i in run.get_inputs()})
                if k != "tweet":
                    z /= np.linalg.norm(z, axis=-1, keepdims=True)
                blocks.append(z)
                if start % (batch * 40) == 0:
                    print(f"q8 {k}: {start + len(r)}/{len(rows)}", flush=True)
        arrays.append(np.concatenate(blocks))
    return arrays


def compare(data, model_dir, head, results, limit, cached):
    rows, xs = load_cache(data)
    te = [i for i, r in enumerate(rows) if r["split"] == "test"]
    if limit is not None:
        te = te[:limit]
    ys = xs[-1][te].numpy()
    native = [x[te].numpy() for x in xs[:-1]]
    if cached is not None:
        quant_rows, quant = load_cache(cached)
        if [r["id"] for r in rows] != [r["id"] for r in quant_rows]:
            raise ValueError("quantized features have different pair IDs")
        q8 = [x[te].numpy() for x in quant[:-1]]
    else:
        q8 = quantized([rows[i] for i in te], data, model_dir)
    run = session(head)
    fp = run.run(outputs, dict(zip(inputs, native)))
    qp = run.run(outputs, dict(zip(inputs, q8)))
    out = {
        "n": len(te),
        "quantized_models": {k: f"{v[0]}/onnx/{v[2]}" for k, v in encoders.items()},
        "mean_clip_cosine": {k: float((a * b).sum(-1).mean()) for k, a, b in zip(inputs[:2], native, q8)},
        "mean_tweet_abs_error": float(np.abs(native[2] - q8[2]).mean()),
        "mean_caption_weight_abs_error": float(np.abs(fp[-1] - qp[-1]).mean()),
        "models": {},
    }
    for k, a, b in zip(outputs[:3], fp, qp):
        pp, qq = a.argmax(-1), b.argmax(-1)
        out["models"][k] = {
            "label_agreement": float((pp == qq).mean()),
            "native": metrics(ys, pp),
            "quantized": metrics(ys, qq),
        }
    dump(out, results)
    print(out)


def cache(data, model_dir, out):
    rows = load(data / "pairs.json")
    out.mkdir(parents=True, exist_ok=True)
    for kind, x in zip(inputs, quantized(rows, data, model_dir)):
        savez(out / f"{kind}.npz", id=[r["id"] for r in rows], x=x)
    for name in ("pairs.json", "stats.json"):
        shutil.copyfile(data / name, out / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--models", type=Path)
    ap.add_argument("--head", type=Path, default=Path("runs/fusion.onnx"))
    ap.add_argument("--results", type=Path, default=Path("results/browser.json"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--cached", type=Path)
    cfg = ap.parse_args()
    if cfg.cache:
        cache(cfg.data, cfg.models, cfg.cache)
    else:
        compare(cfg.data, cfg.models, cfg.head, cfg.results, cfg.limit, cfg.cached)


if __name__ == "__main__":
    main()
