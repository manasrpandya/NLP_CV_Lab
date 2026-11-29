import argparse
import json
import random
import shutil
import tarfile
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from labcore import dump, load
from PIL import Image
from tqdm import tqdm

vqa_url = "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa"
coco_url = "https://s3.amazonaws.com/images.cocodataset.org"
rep_url = "https://facebookresearch.github.io/VQA-Rephrasings/assets/data/vqa_rephrasings.tar.gz"
viz_url = "https://huggingface.co/datasets/lmms-lab-encoder/VizWiz-VQA/resolve"
viz_rev = "d428a2dae984f79cf1b9d99467dfa883e0c30686"
viz_file = "data/val-00000-of-00005-7775fd61bc6a3d98.parquet"
seed = 11


def fetch(url, p):
    if p.is_file():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(15, 60)) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    shutil.copyfileobj(r.raw, f)
            tmp.replace(p)
            return p
        except (OSError, requests.RequestException):
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def coco_rows(root, split):
    name = split.title()
    files = [f"v2_{kind}_{name}_mscoco.zip" for kind in ("Questions", "Annotations")]
    paths = [fetch(f"{vqa_url}/{f}", root / "raw" / f) for f in files]
    with zipfile.ZipFile(paths[0]) as q, zipfile.ZipFile(paths[1]) as a:
        qs = json.loads(q.read(f"v2_OpenEnded_mscoco_{split}2014_questions.json"))["questions"]
        ans = json.loads(a.read(f"v2_mscoco_{split}2014_annotations.json"))["annotations"]
    lookup = {x["question_id"]: x["question"] for x in qs}
    return [
        {
            "id": x["question_id"],
            "image_id": x["image_id"],
            "image": f"{split}2014/COCO_{split}2014_{x['image_id']:012}.jpg",
            "question": lookup[x["question_id"]],
            "question_type": x["question_type"],
            "type": x["answer_type"],
            "answers": [y["answer"] for y in x["answers"]],
        }
        for x in ans
    ]


def rephrasings(root):
    p = fetch(rep_url, root / "raw" / "vqa_rephrasings.tar.gz")
    with tarfile.open(p) as f:
        for member in f.getmembers():
            if not member.name.endswith(".json"):
                continue
            with f.extractfile(member) as stream:
                data = json.load(stream)
            rows = data.get("questions", []) if isinstance(data, dict) else data
            if any("rephrasing_of" in row for row in rows):
                groups = defaultdict(list)
                for row in rows:
                    if "rephrasing_of" in row:
                        groups[row["rephrasing_of"]].append(row["question"])
                return {key: value for key, value in groups.items() if len(value) == 3}
    raise ValueError("no groups of three human rephrasings found")


def viz_rows(root, n):
    import pyarrow.parquet as pq

    p = fetch(f"{viz_url}/{viz_rev}/{viz_file}", root / "raw" / Path(viz_file).name)
    parquet = pq.ParquetFile(p)
    indices = set(random.Random(seed).sample(range(parquet.metadata.num_rows), n))
    rows = []
    offset = 0
    cols = parquet.schema_arrow.names
    selected = [
        x
        for x in (
            "image",
            "question",
            "answers",
            "answer_type",
            "answerable",
            "filename",
            "category",
            "question_id",
        )
        if x in cols
    ]
    for batch in parquet.iter_batches(batch_size=24, columns=selected):
        for i, row in enumerate(batch.to_pylist(), offset):
            if i not in indices:
                continue
            img = row["image"]
            name = row.get("filename") or Path(img.get("path") or f"val_{i}.jpg").name
            rel = f"vizwiz/{name}"
            out = root / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(img["bytes"])
            if isinstance(row["answers"], dict):
                answers = row["answers"]["answer"]
            else:
                answers = [a["answer"] if isinstance(a, dict) else a for a in row["answers"]]
            rows.append(
                {
                    "id": row.get("question_id") or f"viz-{i}",
                    "image": rel,
                    "question": row["question"],
                    "type": row.get("answer_type") or row.get("category") or "other",
                    "answers": answers,
                    "answerable": row.get("answerable"),
                }
            )
        offset += batch.num_rows
    return rows


def open_image(root, row):
    with Image.open(root / row["image"]) as im:
        return im.convert("RGB")


def prepare(root, n_train, n_dev, n_eval, n_rep, n_viz, workers, split="all"):
    rng = random.Random(seed)
    splits = {}
    if split in ("all", "train"):
        rows = coco_rows(root, "train")
        ids = rng.sample(sorted({x["image_id"] for x in rows}), n_train + n_dev)
        train, valid = set(ids[:n_train]), set(ids[n_train:])
        splits.update(
            train=[r for r in rows if r["image_id"] in train], dev=[r for r in rows if r["image_id"] in valid]
        )
        del rows
    if split in ("all", "eval"):
        rows = coco_rows(root, "val")
        test = random.Random(seed).sample(rows, n_eval)
        test_images = {x["image_id"] for x in test}
        groups = rephrasings(root)
        pool = [r for r in rows if r["id"] in groups and r["image_id"] not in test_images]
        pairs = random.Random(seed).sample(pool, n_rep)
        splits.update(test=test, rephrased=[dict(r, rephrasings=groups[r["id"]]) for r in pairs])
        del rows
    images = sorted({r["image"] for rows in splits.values() for r in rows})
    if images:

        def fetch_image(rel):
            fetch(f"{coco_url}/{rel}", root / rel)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(tqdm(pool.map(fetch_image, images), total=len(images), desc="COCO images"))
        for name, rows in splits.items():
            dump(rows, root / f"{name}.json")
            print(name, len(rows), flush=True)
    if split in ("all", "viz"):
        rows = viz_rows(root, n_viz)
        dump(rows, root / "vizwiz.json")
        print("vizwiz", len(rows), flush=True)


def read_split(root, name):
    rows = load(root / f"{name}.json")
    if name == "rephrased":
        return [
            dict(r, id=f"{r['id']}/{i}", group=r["id"], variant=i, question=q)
            for r in rows
            for i, q in enumerate([r["question"], *r["rephrasings"]])
        ]
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--train-images", type=int, default=3600)
    p.add_argument("--dev-images", type=int, default=400)
    p.add_argument("--eval-questions", type=int, default=512)
    p.add_argument("--rephrased-groups", type=int, default=128)
    p.add_argument("--viz-questions", type=int, default=160)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--split", choices=("all", "train", "eval", "viz"), default="all")
    args = p.parse_args()
    prepare(
        args.data,
        args.train_images,
        args.dev_images,
        args.eval_questions,
        args.rephrased_groups,
        args.viz_questions,
        args.workers,
        args.split,
    )


if __name__ == "__main__":
    main()
