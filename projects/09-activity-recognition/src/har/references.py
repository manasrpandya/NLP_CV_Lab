import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from labcore import dev, dump, load
from transformers import AutoImageProcessor, CLIPModel, CLIPProcessor, VideoMAEForVideoClassification

from har.constants import labels, nframes, sweep
from har.data import frames, midpoint
from har.extract import hardware, sync
from har.metrics import score, small

clip = "openai/clip-vit-base-patch32"
clip_rev = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
videomae = "MCG-NJU/videomae-base-finetuned-kinetics"
video_rev = "488eb9a0565f257b32866000305c8178965eb9f6"
actions = (
    "doing a cartwheel",
    "clapping their hands",
    "diving into water",
    "playing golf",
    "doing a pull-up",
    "doing a push-up",
    "riding a bicycle",
    "shooting a basketball",
)
templates = ("a photo of a person {}.", "a video frame of a person {}.", "someone {}.")
kinetics = (
    ("cartwheeling",),
    ("clapping",),
    ("diving cliff", "springboard diving"),
    ("golf chipping", "golf driving", "golf putting"),
    ("pull ups",),
    ("push up",),
    ("riding a bike",),
    ("shooting basketball",),
)


def clip_predictor(device):
    mv = CLIPModel.from_pretrained(clip, revision=clip_rev).to(device).eval()
    proc = CLIPProcessor.from_pretrained(clip, revision=clip_rev, use_fast=False)
    prompts = [t.format(a) for a in actions for t in templates]
    text = proc(text=prompts, padding=True, return_tensors="pt").to(device)
    emb = mv.get_text_features(**text)
    # transformers releases return either embeddings or a pooled model output
    emb = emb if isinstance(emb, torch.Tensor) else emb.pooler_output
    proto = norm(norm(emb).reshape(len(labels), len(templates), -1).mean(dim=1))

    def predict(ims):
        img = proc(images=ims, return_tensors="pt").to(device)
        v = mv.get_image_features(**img)
        return norm(v if isinstance(v, torch.Tensor) else v.pooler_output) @ proto.T

    return predict


def norm(x):
    return torch.nn.functional.normalize(x, dim=-1)


def video_predictor(device):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    mv = (
        VideoMAEForVideoClassification.from_pretrained(
            videomae, revision=video_rev, dtype=dtype, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    proc = AutoImageProcessor.from_pretrained(videomae, revision=video_rev, use_fast=False)
    ids = {name: i for i, name in mv.config.id2label.items()}
    groups = [[ids[name] for name in group] for group in kinetics]

    def predict(ims):
        x = proc(ims, return_tensors="pt").pixel_values.to(device=device, dtype=dtype)
        logits = mv(pixel_values=x).logits.float()
        return torch.stack([logits[:, g].amax(dim=1) for g in groups], dim=-1)

    return predict


@torch.inference_mode()
def run(data, key):
    torch.set_num_threads(2)
    device = dev()
    k = nframes if key == "clip" else 16
    ns = sweep if key == "clip" else (k,)
    predict = clip_predictor(device) if key == "clip" else video_predictor(device)
    fold = [r for r in load(data / "manifest.json") if r["split"] == "test"]
    iy = np.array([r["y"] for r in fold])
    bench = set(midpoint(len(fold), 24))
    ms, all_logits = {j: [] for j in ns}, {j: [] for j in ns}
    predict(frames(data / fold[0]["path"], k))
    for i, r in enumerate(fold):
        ims = frames(data / r["path"], k)
        sync(device)
        t = perf_counter()
        z = predict(ims).cpu().numpy()
        if i in bench:
            ms[k].append(1e3 * (perf_counter() - t))
        for j in ns:
            ids = midpoint(k, j)
            row = z[ids].mean(0) if key == "clip" else z[0]
            all_logits[j].append(row)
            if i in bench and j != k:
                t = perf_counter()
                predict([ims[h] for h in ids]).cpu()
                ms[j].append(1e3 * (perf_counter() - t))
        if (i + 1) % 40 == 0:
            print(f"{key}: {i + 1}/{len(fold)}", flush=True)
    res = {j: score(np.stack(all_logits[j]), iy, np.median(ms[j])) for j in ns}
    return {
        "hardware": hardware(device),
        "method": res[k],
        "frame_sweep": {str(j): small(r) for j, r in res.items()} if key == "clip" else {},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=("clip", "videomae"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/references"))
    args = p.parse_args()
    dump(run(args.data, args.key), args.out / f"{args.key}.json")


if __name__ == "__main__":
    main()
