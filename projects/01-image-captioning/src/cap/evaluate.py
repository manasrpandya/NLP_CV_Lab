import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    BlipForConditionalGeneration,
    CLIPModel,
    CLIPProcessor,
    VisionEncoderDecoderModel,
)

from cap.data import image_tensor, layout, photo_id, rows
from cap.generate import describe, encode, generate
from cap.metrics import caption_scores
from cap.model import decode, load_model

clip_id = "openai/clip-vit-base-patch32"
refs = {
    "blip": "Salesforce/blip-image-captioning-base",
    "git": "microsoft/git-base",
    "vitgpt2": "nlpconnect/vit-gpt2-image-captioning",
}


def reference(kind, device, path=None):
    repo = path or refs[kind]
    if kind == "vitgpt2":
        processor = AutoImageProcessor.from_pretrained(repo)
        tok = AutoTokenizer.from_pretrained(repo)
        mdl = VisionEncoderDecoderModel.from_pretrained(repo)
    else:
        processor = tok = AutoProcessor.from_pretrained(repo)
        cls = BlipForConditionalGeneration if kind == "blip" else AutoModelForCausalLM
        mdl = cls.from_pretrained(repo)
    mdl = mdl.to(device).eval()

    def predict(images):
        inputs = processor(images=images, return_tensors="pt").to(device)
        ids = mdl.generate(**inputs, max_new_tokens=22, num_beams=1, do_sample=False)
        return tok.batch_decode(ids, skip_special_tokens=True), [None] * len(images)

    return mdl, predict


def own(args, device):
    mdl = load_model(args.model, args.kind, device)
    words = json.loads((args.model / "words.json").read_text())

    def predict(paths, seed, maps=False):
        x = torch.stack([image_tensor(p, 96 if args.kind == "cnn" else 224) for p in paths])
        f = encode(mdl, x.to(device))
        ids = generate(mdl, f, args.mode, seed=seed)
        heat = [None] * len(paths)
        if maps:
            a = decode(mdl, f, ids[:, :-1], maps=True)[1].cpu().tolist()
            heat = [
                [{"word": words[k], "weights": m} for k, m in zip(seq[1:], maps) if k >= 4]
                for seq, maps in zip(ids.tolist(), a)
            ]
        return [describe(seq[1:], words) for seq in ids.tolist()], heat

    return mdl, predict


@torch.inference_mode()
def clip_scores(images, caps, device, bs, graph=None, repo=clip_id):
    proc = CLIPProcessor.from_pretrained(repo, use_fast=False)
    if graph:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        session = ort.InferenceSession(graph, sess_options=opts, providers=["CPUExecutionProvider"])
    else:
        mdl = CLIPModel.from_pretrained(repo).to(device).eval()
    result = []
    for i in range(0, len(images), bs):
        ims = [Image.open(p).convert("RGB") for p in images[i : i + bs]]
        text = ["A photo depicts " + c for c in caps[i : i + bs]]
        if graph:
            batch = proc(images=ims, text=text, padding=True, truncation=True, return_tensors="np")
            txt, img = session.run(
                ["text_embeds", "image_embeds"], {x.name: batch[x.name] for x in session.get_inputs()}
            )
            dot = np.sum(txt * img, axis=-1)
            sim = dot / (np.linalg.norm(txt, axis=-1) * np.linalg.norm(img, axis=-1))
            result.extend((2.5 * np.maximum(sim, 0)).tolist())
        else:
            batch = proc(images=ims, text=text, padding=True, truncation=True, return_tensors="pt")
            out = mdl(**batch.to(device))
            sim = (out.image_embeds * out.text_embeds).sum(-1)
            result.extend((2.5 * sim.clamp_min(0)).cpu().tolist())
    return result


@torch.inference_mode()
def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    seen = None
    if args.exclude_flickr8k:
        seen = {photo_id(name) for name in layout(args.data.parent, "flickr8k")}
    samples = rows(args.data, args.split, args.limit, args.seed, exclude=seen)
    paths = [args.data / "images" / s["image"] for s in samples]
    is_ref = args.kind in refs
    if is_ref:
        mdl, pred = reference(args.kind, device, args.reference)
    else:
        mdl, pred = own(args, device)
    params = sum(p.numel() for p in mdl.parameters())

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def predict(batch, seed, maps=False):
        if is_ref:
            return pred([Image.open(p).convert("RGB") for p in batch])
        return pred(batch, seed, maps)

    predict(paths[:1], args.seed)
    caps, heat, latency = [], [], []
    for i in range(0, len(paths), args.batch_size):
        batch = paths[i : i + args.batch_size]
        sync()
        t = time.perf_counter()
        c, a = predict(batch, args.seed + i, maps=args.maps)
        sync()
        latency.extend([1000 * (time.perf_counter() - t) / len(batch)] * len(batch))
        caps.extend(c)
        heat.extend(a)
    single = []
    for p in paths[:12]:
        sync()
        t = time.perf_counter()
        predict([p], args.seed)
        sync()
        single.append(1000 * (time.perf_counter() - t))
    del predict, mdl
    pred = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
    scores, each = caption_scores([s["refs"] for s in samples], caps)
    clip = (
        clip_scores(paths, caps, device, args.batch_size, args.clip_graph, args.clip_model)
        if args.clip
        else [None] * len(caps)
    )
    out = {
        "kind": args.kind,
        "mode": "greedy" if is_ref else args.mode,
        "images": len(samples),
        "dataset": args.data.name,
        "split": args.split,
        "seed": args.seed,
        "params": params,
        "flickr8k_disjoint": args.exclude_flickr8k,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "device": str(device),
        "batch_size": args.batch_size,
        "ms": statistics.mean(latency),
        "ms_median": statistics.median(latency),
        "single_ms_median": statistics.median(single),
        "batch_timing_with_maps": args.maps,
        "no_repeat_ngram": None if is_ref else 3,
        "clip_precision": "uint8 ONNX" if args.clip_graph else "float32" if args.clip else None,
        **scores,
        "clip": statistics.mean(clip) if args.clip else None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    detail = [
        {**r, "caption": c, "cider": sc, "clip": cl, "attention": a}
        for r, c, sc, cl, a in zip(samples, caps, each, clip, heat)
    ]
    path = args.details or args.out.with_suffix(".details.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(detail))
    print(out, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["cnn", "vit", *refs])
    p.add_argument("--model", type=Path)
    p.add_argument("--reference")
    p.add_argument("--mode", choices=["greedy", "beam", "nucleus"], default="greedy")
    p.add_argument("--data", type=Path, default=Path("data/flickr8k"))
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--exclude-flickr8k", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--details", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--clip", action="store_true")
    p.add_argument("--clip-graph", type=Path)
    p.add_argument("--clip-model", default=clip_id)
    p.add_argument("--maps", action="store_true")
    args = p.parse_args()
    args.clip = args.clip or args.clip_graph is not None
    if args.kind not in refs and args.model is None:
        p.error("--model is required for cnn and vit")
    run(args)


if __name__ == "__main__":
    main()
