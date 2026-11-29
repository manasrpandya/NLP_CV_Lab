import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from labcore import dev, dump, load, seed_all
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BlipForQuestionAnswering,
    BlipProcessor,
    ViltForQuestionAnswering,
    ViltProcessor,
)

from .clip import Encoder, Head, batches
from .data import open_image, read_split, seed
from .metrics import Prior, consistency, summarize
from .train import cached

repos = {
    "vilt": ("dandelin/vilt-b32-finetuned-vqa", "d0a1f6ab88522427a7ae76ceb6e1e1e7b68a1d08"),
    "blip": ("Salesforce/blip-vqa-base", "787b3d35d57e49572baabd22884b3d5a05acf072"),
    "smol": ("HuggingFaceTB/SmolVLM-256M-Instruct", "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"),
}
prompt = "Answer in a short phrase. "


def load_head(out, device):
    labels = load(out / "labels.json")
    head = Head(len(labels)).to(device).eval()
    head.load_state_dict(torch.load(out / "head.pt", map_location=device, weights_only=True))
    return head, labels


class ClipQA:
    def __init__(self, out, device):
        self.head, self.labels = load_head(out, device)
        self.enc = Encoder(device)
        self.params = sum(p.numel() for p in self.enc.mdl.parameters())
        self.params += sum(p.numel() for p in self.head.parameters())

    @torch.inference_mode()
    def __call__(self, images, qs):
        x = self.enc.vision(self.enc.pixels(images))
        q = self.enc.text(qs)
        return self.classify(x, q)

    @torch.inference_mode()
    def classify(self, x, q):
        idx = self.head(x, q).argmax(-1).tolist()
        return [self.labels[i] for i in idx]


class Reference:
    def __init__(self, name, device):
        self.name = name
        self.device = device
        repo, rev = repos[name]
        processors = {"vilt": ViltProcessor, "blip": BlipProcessor, "smol": AutoProcessor}
        models = {
            "vilt": ViltForQuestionAnswering,
            "blip": BlipForQuestionAnswering,
            "smol": AutoModelForImageTextToText,
        }
        self.proc = processors[name].from_pretrained(repo, revision=rev, use_fast=False)
        self.dtype = torch.float16 if name == "smol" and device.type == "cuda" else torch.float32
        self.mdl = models[name].from_pretrained(repo, revision=rev, dtype=self.dtype).eval().to(device)
        if self.name == "smol":
            self.proc.tokenizer.padding_side = "left"
            self.proc.image_processor.do_image_splitting = False
            self.proc.image_processor.size = {"longest_edge": 512}
        self.params = sum(p.numel() for p in self.mdl.parameters())

    @torch.inference_mode()
    def __call__(self, images, qs):
        if self.name == "smol":
            chat = [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": prompt + q},
                        ],
                    }
                ]
                for q in qs
            ]
            txt = self.proc.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
            ims = []
            for image in images:
                im = image.copy()
                im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                ims.append([im])
            x = self.proc(images=ims, text=txt, padding=True, return_tensors="pt").to(
                self.device, dtype=self.dtype
            )
            ids = self.mdl.generate(**x, max_new_tokens=16, do_sample=False)
            return [
                a.strip()
                for a in self.proc.batch_decode(ids[:, x["input_ids"].shape[1] :], skip_special_tokens=True)
            ]
        x = self.proc(images=images, text=qs, padding=True, truncation=True, return_tensors="pt").to(
            self.device
        )
        if self.name == "vilt":
            ids = self.mdl(**x).logits.argmax(-1).tolist()
            return [self.mdl.config.id2label[i] for i in ids]
        ids = self.mdl.generate(**x, max_new_tokens=12, do_sample=False)
        return [a.strip() for a in self.proc.batch_decode(ids, skip_special_tokens=True)]


def benchmark(run, root, rows, device, n=32):
    ims = [(open_image(root, r), r["question"]) for r in rows[: n + 5]]
    for im, q in ims[:5]:
        run([im], [q])
    times = []
    for im, q in ims[5:]:
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        run([im], [q])
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((perf_counter() - start) * 1000)
    return {"p50": float(np.median(times)), "p90": float(np.quantile(times, 0.9)), "n": len(times)}


def evaluate(args):
    device = dev()
    torch.set_num_threads(4)
    seed_all(seed)
    key = args.model
    params = 0
    if key == "prior":
        prior = Prior(read_split(args.data, "train"))

        def run(ims, qs):
            return [prior(q) for q in qs]
    elif key == "clip":
        run = ClipQA(args.out, device)
        params = run.params
    else:
        run = Reference(key, device)
        params = run.params
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    out = {
        "model": key,
        "params": params,
        "fp32_mb": params * 4 / 1e6,
        "hardware": hardware,
        "dtype": str(getattr(run, "dtype", torch.float32)).split(".")[-1],
    }
    output_path = args.out / f"{key}.json"
    pred_path = args.out / f"{key}-preds.json"
    preds_by_split = load(pred_path) if pred_path.is_file() else {}
    if output_path.is_file():
        previous = load(output_path)
        out.update({k: v for k, v in previous.items() if k not in ("hardware", "model", "params", "fp32_mb")})
    for name in args.splits:
        rows = read_split(args.data, name)
        ids = [r["id"] for r in rows]
        existing = preds_by_split.get(name)
        if existing and ids == existing["ids"] and name in out:
            continue
        if key == "clip" and (args.out / "features" / f"{name}.pt").is_file():
            _, x, q = cached(args.data, args.out / "features", name)
            pred = run.classify(x.to(device), q.to(device))
            if name == "test":
                perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
                wrong = run.classify(x[perm].to(device), q.to(device))
                out["shuffled_images"] = summarize(rows, wrong)
        else:
            pred = []
            for group in tqdm(
                batches(rows, args.bs), total=(len(rows) + args.bs - 1) // args.bs, desc=f"{key}/{name}"
            ):
                ims = [open_image(args.data, r) for r in group] if key != "prior" else []
                pred.extend(run(ims, [r["question"] for r in group]))
        preds_by_split[name] = {"ids": ids, "answers": pred}
        out[name] = consistency(rows, pred) if name == "rephrased" else summarize(rows, pred)
        if name == "test":
            out["latency_ms"] = benchmark(run, args.data, rows, device)
        dump(preds_by_split, pred_path)
        dump(out, output_path)
        print(key, name, out[name], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=("prior", "clip", *repos))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--splits", nargs="+", default=["test", "vizwiz", "rephrased"])
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
