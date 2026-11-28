import csv
import io
from dataclasses import dataclass
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import pyarrow.parquet as pq

from .assets import dataset_path
from .ocr import Region


@dataclass
class Sample:
    name: str
    im: np.ndarray
    words: list[Region]


def decode(data):
    im = cv.imdecode(np.frombuffer(data, dtype=np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ValueError("invalid image")
    return im


def regions(coords, texts):
    out = []
    for xy, text in zip(coords, texts, strict=True):
        quad = np.array(xy, np.float32).reshape(4, 2)
        start = int(np.argmin(quad.sum(axis=1)))
        quad = np.roll(quad, -start, axis=0)
        if cv.contourArea(quad, oriented=True) < 0:
            quad = quad[[0, 3, 2, 1]]
        if text.strip() and cv.contourArea(quad) > 1:
            out.append(Region(quad, text.strip()))
    return out


def english():
    with (
        ZipFile(dataset_path("en", "ch4_test_images.zip")) as ims,
        ZipFile(dataset_path("en", "Challenge4_Test_Task1_GT.zip")) as gt,
    ):
        files = {n.rsplit("/", 1)[-1]: n for n in gt.namelist()}
        names = sorted(
            (n for n in ims.namelist() if n.endswith(".jpg")), key=lambda n: int(n.split("_")[-1][:-4])
        )
        for name in names:
            base = name.rsplit("/", 1)[-1]
            reader = csv.reader(io.StringIO(gt.read(files[f"gt_{base[:-4]}.txt"]).decode("utf-8-sig")))
            rows = [row for row in reader if len(row) >= 9]
            yield Sample(
                base,
                decode(ims.read(name)),
                regions([[float(v) for v in row[:8]] for row in rows], [",".join(row[8:]) for row in rows]),
            )


def hindi():
    table = pq.ParquetFile(dataset_path("hi", "hindi/test-00000-of-00001.parquet"))
    for batch in table.iter_batches(batch_size=4):
        for row in batch.to_pylist():
            yield Sample(row["id"], decode(row["image"]["bytes"]), regions(row["bboxes"], row["text"]))


def samples(lang):
    return english() if lang == "en" else hindi()
