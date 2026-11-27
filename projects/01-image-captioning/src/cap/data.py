import argparse
import csv
import json
import random
import re
import subprocess
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

karpathy = "https://media.githubusercontent.com/media/Delphboy/karpathy-splits/main"
hub = "https://huggingface.co/datasets"
specials = ["<pad>", "<bos>", "<eos>", "<unk>"]


def fetch(url, dst):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        subprocess.run(["curl", "-fLsS", "--retry", "4", url, "-o", str(tmp)], check=True)
        tmp.replace(dst)
    return dst


def layout(root, name):
    p = fetch(f"{karpathy}/dataset_{name}.json", root / f"dataset_{name}.json")
    return {r["filename"]: r for r in json.loads(p.read_text())["images"]}


def key(refs):
    return tuple(sorted(" ".join(re.findall(r"\w+", r.lower())) for r in refs))


def manifest(entries):
    return [
        {
            "image": r["filename"],
            "refs": [s["raw"].strip() for s in r["sentences"]],
            "tokens": [s["tokens"] for s in r["sentences"]],
        }
        for r in sorted(entries, key=lambda r: r["filename"])
    ]


def prepare_sample(root, counts, seed):
    entries = layout(root, "flickr8k")
    out = root / "flickr8k-sample"
    (out / "images").mkdir(parents=True, exist_ok=True)
    source = f"{hub}/intro/flickr8k/resolve/main"

    def download(r):
        name = r["filename"]
        dst = out / "images" / name
        if dst.exists():
            return
        split = {"val": "dev"}.get(r["split"], r["split"])
        for folder in [split, *sorted({"train", "dev", "test"} - {split})]:
            try:
                fetch(f"{source}/{folder}/{name}", dst)
                return
            except subprocess.CalledProcessError:
                continue
        raise FileNotFoundError(name)

    with ThreadPoolExecutor(max_workers=16) as pool:
        for split, count in zip(("train", "val", "test"), counts):
            group = sorted((r for r in entries.values() if r["split"] == split), key=lambda r: r["filename"])
            selected = random.Random(seed).sample(group, count)
            for i, _ in enumerate(pool.map(download, selected), 1):
                if i % 100 == 0:
                    print(f"{split}: {i}/{count}", flush=True)
            (out / f"{split}.json").write_text(json.dumps(manifest(selected)))
            print(f"flickr8k {split}: {count} images", flush=True)


def prepare_transfer(root, shards=5):
    p = fetch(
        "https://github.com/mehdidc/retrieval_annotations/releases/download/1.0.0/"
        "flickr30k_test_karpathy.txt",
        root / "flickr30k_test_karpathy.txt",
    )
    refs = defaultdict(list)
    with p.open() as f:
        for row in csv.DictReader(f):
            refs[row["image"]].append(row["caption"])
    by_caption = {key(v): name for name, v in refs.items()}
    out = root / ("flickr30k" if shards == 5 else f"flickr30k-shard{shards}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    if (out / "test.json").exists():
        return
    source = f"{hub}/clip-benchmark/wds_flickr30k/resolve/main/test"
    samples = []
    for i in range(shards):
        p = fetch(f"{source}/{i}.tar?download=true", root / f"flickr30k-{i}.tar")
        with tarfile.open(p) as archive:
            for item in archive:
                if not item.name.endswith(".txt"):
                    continue
                captions = archive.extractfile(item).read().decode().splitlines()
                filename = by_caption[key(captions)]
                im = archive.extractfile(item.name.removesuffix(".txt") + ".jpg")
                (out / "images" / filename).write_bytes(im.read())
                samples.append({"image": filename, "refs": refs[filename]})
    expected = len(refs) if shards == 5 else 200 * shards
    if len({r["image"] for r in samples}) != expected or len(samples) != expected:
        raise ValueError(f"Flickr30k contains {len(samples)} matches, expected {expected}")
    print(f"flickr30k test: {len(samples)}/{len(refs)}", flush=True)
    (out / "test.json").write_text(json.dumps(sorted(samples, key=lambda r: r["image"])))


def prepare(root, name):
    import pyarrow.parquet as pq

    entries = layout(root, name)
    out = root / name
    (out / "images").mkdir(parents=True, exist_ok=True)
    splits = ("train", "val", "test")
    if all((out / f"{s}.json").exists() for s in splits):
        return
    source = f"{hub}/intro/flickr8k/resolve/refs%2Fconvert%2Fparquet/default"
    for split, count in [("test", 1), ("dev", 1), ("train", 2)]:
        for i in range(count):
            file = f"{i:04d}.parquet"
            p = fetch(f"{source}/{split}/{file}?download=true", root / f"{split}-{file}")
            for batch in pq.ParquetFile(p).iter_batches(batch_size=32, columns=["image"]):
                for im in batch.column(0).to_pylist():
                    dst = out / "images" / Path(im["path"]).name
                    if dst.name in entries and not dst.exists():
                        dst.write_bytes(im["bytes"])
    for split in sorted(splits):
        samples = manifest(
            r for name, r in entries.items() if r["split"] == split and (out / "images" / name).exists()
        )
        expected = sum(r["split"] == split for r in entries.values())
        print(f"{name} {split}: {len(samples)}/{expected}", flush=True)
        if len(samples) != expected:
            raise ValueError(f"{name}/{split} is missing {expected - len(samples)} images")
        (out / f"{split}.json").write_text(json.dumps(sorted(samples, key=lambda r: r["image"])))


def photo_id(filename):
    return Path(filename).stem.split("_", 1)[0]


def rows(root, split, limit=0, seed=42, exclude=None):
    samples = json.loads((root / f"{split}.json").read_text())
    if exclude:
        samples = [r for r in samples if photo_id(r["image"]) not in exclude]
    return sorted(random.Random(seed).sample(samples, limit), key=lambda r: r["image"]) if limit else samples


def vocab(samples, min_count=2):
    counts = Counter(w for r in samples for sent in r["tokens"] for w in sent)
    return specials + sorted(w for w, n in counts.items() if n >= min_count and w not in specials)


def image_tensor(p, size, mean=(0.5,) * 3, std=(0.5,) * 3):
    with Image.open(p) as im:
        a = np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR))
    a = torch.from_numpy(a.copy()).permute(2, 0, 1).float().div_(255)
    return (a - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]


class Images(Dataset):
    def __init__(self, root, samples, size=224, mean=(0.5,) * 3, std=(0.5,) * 3):
        self.root, self.samples = root, samples
        self.size, self.mean, self.std = size, mean, std

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return image_tensor(self.root / "images" / self.samples[i]["image"], self.size, self.mean, self.std)


class Captions(Dataset):
    def __init__(self, images, samples, words, length=26):
        self.images = images
        self.ids = {w: i for i, w in enumerate(words)}
        self.length = length
        self.pairs = [(i, self.encode(sent)) for i, r in enumerate(samples) for sent in r["tokens"]]

    def encode(self, sent):
        ids = [1] + [self.ids.get(w, 3) for w in sent[: self.length - 2]] + [2]
        return torch.tensor(ids + [0] * (self.length - len(ids)))

    def __getitem__(self, i):
        idx, ids = self.pairs[i]
        return self.images[idx], ids

    def __len__(self):
        return len(self.pairs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--name", choices=["flickr8k", "flickr30k"], default="flickr8k")
    p.add_argument("--sample", type=int, nargs=3, metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--flickr30k-shards", type=int, choices=range(1, 6), default=5)
    args = p.parse_args()
    if args.sample:
        if args.name != "flickr8k" or any(n < 1 for n in args.sample):
            p.error("--sample needs positive Flickr8k split counts")
        prepare_sample(args.root, args.sample, args.seed)
    elif args.name == "flickr30k":
        prepare_transfer(args.root, args.flickr30k_shards)
    else:
        prepare(args.root, args.name)


if __name__ == "__main__":
    main()
