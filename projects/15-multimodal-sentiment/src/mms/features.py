import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from labcore import load
from transformers import AutoModelForSequenceClassification, AutoTokenizer, CLIPImageProcessor, CLIPModel

from mms.data import read_im, tweet_input

clip = "openai/clip-vit-base-patch32"
clip_rev = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
tweet = "cardiffnlp/twitter-roberta-base-sentiment-latest"
tweet_rev = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
dims = {"caption": 512, "image": 512, "tweet": 3}


def norm(x):
    return torch.nn.functional.normalize(x.float(), dim=-1)


def savez(p, **arrays):
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(p)


@torch.inference_mode()
def encode(data, kind, device, bs):
    ds = load(data / "pairs.json")
    out = data / f"{kind}.npz"
    if out.exists():
        with np.load(out, allow_pickle=False) as cache:
            if cache["id"].tolist() == [r["id"] for r in ds]:
                print(f"using {out}", flush=True)
                return
    dtype = torch.float16 if device == "cuda" else torch.float32
    if kind == "tweet":
        tok = AutoTokenizer.from_pretrained(tweet, revision=tweet_rev)
        mdl = (
            AutoModelForSequenceClassification.from_pretrained(tweet, revision=tweet_rev, dtype=dtype)
            .to(device)
            .eval()
        )
    else:
        if kind == "caption":
            tok = AutoTokenizer.from_pretrained(clip, revision=clip_rev)
        else:
            proc = CLIPImageProcessor.from_pretrained(clip, revision=clip_rev)
        mdl = CLIPModel.from_pretrained(clip, revision=clip_rev, dtype=dtype).to(device).eval()
    with ZipFile(data / "mvsa.zip") as archive:
        blocks = []
        for start in range(0, len(ds), bs):
            rows = ds[start : start + bs]
            txt = [r["text"] for r in rows]
            if kind == "tweet":
                x = tok(
                    [tweet_input(t) for t in txt],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128,
                ).to(device)
                z = mdl(**x).logits.float()
            elif kind == "caption":
                x = tok(txt, return_tensors="pt", padding=True, truncation=True, max_length=77)
                z = norm(mdl.get_text_features(**x.to(device)))
            else:
                pics = [read_im(archive, r["image"]) for r in rows]
                x = proc(images=pics, return_tensors="pt").pixel_values.to(device, dtype=dtype)
                z = norm(mdl.get_image_features(pixel_values=x))
            blocks.append(z.cpu().numpy())
            if start % (bs * 25) == 0:
                print(f"{kind}: {start + len(rows)}/{len(ds)}", flush=True)
    z = np.concatenate(blocks)
    if z.shape != (len(ds), dims[kind]) or not np.isfinite(z).all():
        raise ValueError(f"unexpected features for {kind}: {z.shape}")
    savez(out, id=[r["id"] for r in ds], x=z)


def load_cache(data):
    rows = load(data / "pairs.json")
    ids = [r["id"] for r in rows]
    arrays = []
    for kind in dims:
        with np.load(data / f"{kind}.npz", allow_pickle=False) as cache:
            if cache["id"].tolist() != ids:
                raise ValueError(f"stale feature cache: {kind}")
            arrays.append(torch.from_numpy(cache["x"]))
    return rows, (*arrays, torch.tensor([r["y"] for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=dims)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--batch-size", type=int, default=32)
    cfg = ap.parse_args()
    torch.set_num_threads(2)
    encode(cfg.data, cfg.kind, cfg.device, cfg.batch_size)


if __name__ == "__main__":
    main()
