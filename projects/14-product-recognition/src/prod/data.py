import hashlib
import io
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

repo = "ashraq/fashion-product-images-small"
fields = ("category", "type", "colour", "gender", "usage")
columns = ("masterCategory", "articleType", "baseColour", "gender", "usage")
caps = (6000, 1000, 1000)
root = Path("runs")


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.casefold())


def fold(title):
    key = " ".join(words(title)).encode()
    bucket = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") % 100
    return 0 if bucket < 76 else 1 if bucket < 88 else 2


def read(caps=caps):
    path = Path(
        snapshot_download(
            repo,
            repo_type="dataset",
            revision="3859c76db2f6f3d3b9a3863345e3ccdbff75879d",
            allow_patterns="data/*.parquet",
        )
    )
    pools = [[], [], []]
    seen = set()
    for shard in sorted(path.glob("data/*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(
            batch_size=128, columns=["id", "image", "productDisplayName", *columns]
        ):
            for row in batch.to_pylist():
                title = row["productDisplayName"]
                labels = [row[key] for key in columns]
                if not title or not all(labels) or not row["image"] or row["id"] in seen:
                    continue
                seen.add(row["id"])
                pools[fold(title)].append((row["id"], title, labels, row["image"]["bytes"]))
    labels = [
        sorted(key for key, n in Counter(row[2][i] for row in pools[0]).items() if n >= 100)
        for i in range(len(fields))
    ]
    index = [{s: j for j, s in enumerate(group)} for group in labels]
    out = []
    for i, pool in enumerate(pools):
        random.Random(1400 + i).shuffle(pool)
        rows = []
        for sku, title, values, raw in pool:
            if not raw or not all(v in ix for ix, v in zip(index, values, strict=True)):
                continue
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.verify()
            except (OSError, ValueError, SyntaxError):
                continue
            rows.append((sku, title, [ix[v] for ix, v in zip(index, values, strict=True)], raw))
            if len(rows) == caps[i]:
                break
        out.append(rows)
    return out, labels


def image(row):
    with Image.open(io.BytesIO(row[3])) as im:
        return im.convert("RGB")


def square(im):
    side = max(im.size)
    bg = Image.new("RGB", (side, side), "white")
    bg.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return bg
