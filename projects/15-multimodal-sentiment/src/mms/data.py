import argparse
import csv
import hashlib
import io
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import requests
from labcore import dump
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

archive_url = (
    "https://huggingface.co/datasets/xwycyj/MVSA-Single/resolve/"
    "dc9353a7439bc17decab3618fccf0392bfb8e175/data.zip"
)
label_url = (
    "https://raw.githubusercontent.com/cleopatra-itn/fair_multimodal_sentiment/"
    "554000945e3ecf084c213c3948773614ee49ef08/data/mvsa_single/valid_pairlist.txt"
)
labels = ("negative", "neutral", "positive")
label_ids = {0: 1, 1: 2, 2: 0}
seed = 15


def fetch(url, p):
    if p.exists():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".partial")
    with requests.get(url, stream=True, timeout=(20, 90)) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                f.write(chunk)
    tmp.replace(p)


def pooled(txt, img):
    if txt == img or img == 1:
        return txt
    if txt == 1:
        return img
    return None


def read_im(archive, name):
    with Image.open(io.BytesIO(archive.read(name))) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def clean_caption(txt):
    return " ".join(txt.split())


def tweet_input(txt):
    return re.sub(r"https?\S+", "http", re.sub(r"(?<!\S)@\S+", "@user", clean_caption(txt)))


def caption_key(txt):
    txt = re.sub(r"https?\S+|(?<!\S)@\w+|^rt\b", " ", txt.lower())
    return " ".join(re.findall(r"\w+", txt))


def duplicate_groups(rows):
    parents = list(range(len(rows)))
    seen = {}

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, row in enumerate(rows):
        for key in (row["im_hash"], row["caption_key"]):
            if key:
                parents[root(i)] = root(seen.setdefault(key, i))
    return np.array([root(i) for i in range(len(rows))])


def prepare(data):
    fetch(archive_url, data / "mvsa.zip")
    fetch(label_url, data / "labels.csv")
    counts = Counter()
    rows = []
    with ZipFile(data / "mvsa.zip") as archive, (data / "labels.csv").open() as f:
        members = {Path(n).name: n for n in archive.namelist() if "__MACOSX" not in Path(n).parts}
        media_pairs = sum(key.endswith(".jpg") and f"{key[:-4]}.txt" in members for key in members)
        for ident, yy, tt, ii in csv.reader(f):
            counts["label_rows"] += 1
            y, t, im = (label_ids[int(k)] for k in (yy, tt, ii))
            target = pooled(t, im)
            if target is None:
                counts["opposite"] += 1
                continue
            if target != y:
                raise ValueError(f"published label conflicts with pooling rule for {ident}")
            try:
                image = members[f"{ident}.jpg"]
                txt = archive.read(members[f"{ident}.txt"])
                try:
                    txt = txt.decode("utf-8")
                except UnicodeDecodeError:
                    counts["latin1"] += 1
                    txt = txt.decode("latin-1")
                txt = clean_caption(txt)
                pic = read_im(archive, image)
            except (KeyError, OSError, ValueError, Image.DecompressionBombError):
                counts["missing_or_invalid"] += 1
                continue
            if not txt:
                counts["empty_caption"] += 1
                continue
            im_hash = hashlib.sha256(str(pic.size).encode() + pic.tobytes()).hexdigest()
            rows.append(
                {
                    "id": ident,
                    "text": txt,
                    "image": image,
                    "y": y,
                    "txt_y": t,
                    "im_y": im,
                    "im_hash": im_hash,
                    "caption_key": caption_key(txt),
                }
            )

    groups = duplicate_groups(rows)
    y = [r["y"] for r in rows]
    folds = StratifiedGroupKFold(10, shuffle=True, random_state=seed)
    for k, (_, ii) in enumerate(folds.split(np.zeros(len(y)), y, groups)):
        split = ("test", "val")[k] if k < 2 else "train"
        for i in ii:
            rows[i]["split"] = split
            rows[i]["group"] = int(groups[i])
    stats = {
        "cleaning": {"media_pairs": media_pairs, **dict(counts)},
        "groups": len(set(groups)),
        "modality_annotations_disagree": sum(r["txt_y"] != r["im_y"] for r in rows),
        "split_labels": {
            s: [sum(r["split"] == s and r["y"] == i for r in rows) for i in range(3)]
            for s in ["train", "val", "test"]
        },
    }
    dump(rows, data / "pairs.json")
    dump(stats, data / "stats.json")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    print(prepare(ap.parse_args().data))


if __name__ == "__main__":
    main()
