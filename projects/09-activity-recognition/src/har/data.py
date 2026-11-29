import argparse
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from labcore import dump

from har.constants import labels

data_repo = "CVML-TueAI/HMDB51"
data_rev = "2f6bb8a260f65aa846d2aafd80ca83a3b075786c"
meta = "data/split1-00000-of-00001.parquet"


def manifest(rows):
    rng = random.Random(9)
    out = []
    for i, label in enumerate(labels):
        train, test = [
            sorted(r["video_path"] for r in rows if r["label"] == label and r["subset"] == subset)
            for subset in (1, 2)
        ]
        if (len(train), len(test)) != (70, 30):
            raise ValueError(f"unexpected official split counts for {label}: {len(train)}, {len(test)}")
        rng.shuffle(train)
        for split, paths in (("train", train[12:]), ("val", train[:12]), ("test", test)):
            out.extend({"path": p, "y": i, "split": split} for p in paths)
    return out


def midpoint(n, k):
    if min(n, k) < 1:
        raise ValueError("frame counts must be positive")
    return ((2 * np.arange(k) + 1) * n) // (2 * k)


def frames(path, k):
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n < 1:
            raise ValueError(f"no frames in {path}")
        ix = midpoint(n, k)
        ims = []
        for j in np.unique(ix):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(j))
            ok, im = cap.read()
            if not ok:
                # some AVI indexes include trailing frames that cannot be decoded by seeking
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                decoded = []
                while True:
                    ok, im = cap.read()
                    if not ok:
                        break
                    decoded.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                if not decoded:
                    raise ValueError(f"cannot decode {path}")
                return [decoded[j] for j in midpoint(len(decoded), k)]
            ims.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        return [ims[j] for j in np.unique(ix, return_inverse=True)[1]]
    finally:
        cap.release()


def prepare(root):
    args = {"repo_id": data_repo, "repo_type": "dataset", "revision": data_rev}
    p = hf_hub_download(filename=meta, **args)
    rows = manifest(pq.read_table(p).to_pylist())
    paths = [r["path"] for r in rows]
    if len(set(paths)) != len(paths):
        raise ValueError("repeat video in manifest")

    def fetch(p):
        return hf_hub_download(filename=p, local_dir=root, **args)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(fetch, paths), 1):
            if i % 100 == 0:
                print(f"downloaded {i}/{len(paths)} clips", flush=True)
    dump(rows, root / "manifest.json")
    print(dict(Counter(r["split"] for r in rows)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    prepare(p.parse_args().data)


if __name__ == "__main__":
    main()
