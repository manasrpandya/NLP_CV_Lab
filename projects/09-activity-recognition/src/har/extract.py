import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from labcore import dev, dump, load
from transformers import AutoImageProcessor, AutoModel

from har.constants import dim, nframes, sweep
from har.data import frames, midpoint

dino = "facebook/dinov2-small"
dino_rev = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def hardware(device):
    return torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_npz(path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **kwargs)
    os.replace(tmp, path)


@torch.inference_mode()
def extract(data, out, batch):
    torch.set_num_threads(2)
    device = dev()
    mdl = AutoModel.from_pretrained(dino, revision=dino_rev).to(device).eval()
    proc = AutoImageProcessor.from_pretrained(dino, revision=dino_rev, use_fast=False)
    rows = load(data / "manifest.json")

    def read(r):
        return frames(data / r["path"], nframes)

    def encode(ims):
        inp = proc(images=ims, return_tensors="pt").pixel_values.to(device)
        return mdl(pixel_values=inp).last_hidden_state[:, 0]

    for split in ("train", "val", "test"):
        path = out / f"{split}.npz"
        if path.exists():
            continue
        fold = [r for r in rows if r["split"] == split]
        feats = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for group in batched(fold, batch):
                seqs = list(pool.map(read, group))
                x = encode([im for seq in seqs for im in seq])
                feats.append(x.cpu().numpy().reshape(len(group), nframes, dim))
                if len(feats) % 20 == 0:
                    print(f"{split}: {min(len(feats) * batch, len(fold))}/{len(fold)}", flush=True)
        save_npz(path, x=np.concatenate(feats), y=[r["y"] for r in fold], paths=[r["path"] for r in fold])

    fold = [r for r in rows if r["split"] == "test"]
    probes = [read(fold[j]) for j in midpoint(len(fold), 24)]
    ms = {}
    for k in sweep:
        ids = midpoint(nframes, k)
        encode([probes[0][j] for j in ids])
        sync(device)
        vals = []
        for seq in probes:
            t = perf_counter()
            encode([seq[j] for j in ids])
            sync(device)
            vals.append(1e3 * (perf_counter() - t))
        ms[str(k)] = float(np.median(vals))
    dump({"hardware": hardware(device), "encoder_ms": ms}, out / "encoder.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/features"))
    p.add_argument("--batch", type=int, default=4)
    args = p.parse_args()
    extract(args.data, args.out, args.batch)


if __name__ == "__main__":
    main()
