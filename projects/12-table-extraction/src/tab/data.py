import argparse
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

import requests
from labcore import dump

official = "https://huggingface.co/datasets/bsmock/pubtables-1m/resolve/main"
structure_repo = "docling-project/PubTables-1M_OTSL-v1.1"
viewer = "https://datasets-server.huggingface.co"


def members(kind):
    url = f"{official}/PubTables-1M-{kind}_Test.tar.gz"
    with requests.get(url, stream=True, timeout=(30, 90)) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
            for member in archive:
                if member.isfile():
                    yield PurePosixPath(member.name).name, archive.extractfile(member).read()


def detection(out, count):
    images = out / "pages"
    images.mkdir(parents=True, exist_ok=True)
    pages = {}
    stream = members("Detection_Images")
    try:
        for filename, content in stream:
            if filename.endswith(".jpg"):
                (images / filename).write_bytes(content)
                pages[filename] = None
                if len(pages) == count:
                    break
    finally:
        stream.close()

    remaining = set(pages)
    for filename, content in members("Detection_Annotations"):
        key = Path(filename).with_suffix(".jpg").name
        if key not in remaining:
            continue
        doc = ElementTree.fromstring(content)
        pages[key] = [
            {
                "box": [float(obj.findtext(f"bndbox/{axis}")) for axis in ("xmin", "ymin", "xmax", "ymax")],
                "label": obj.findtext("name"),
            }
            for obj in doc.findall("object")
        ]
        remaining.remove(key)
        if not remaining:
            break
    if remaining or len(pages) != count:
        raise RuntimeError(f"incomplete detection subset, missing annotations for {sorted(remaining)}")
    dump(pages, out / "pages.json")


def structure(out, count):
    images = out / "crops"
    images.mkdir(parents=True, exist_ok=True)
    args = {"dataset": structure_repo, "config": "default", "split": "test"}

    def save(record):
        row = record["row"]
        name = row["filename"]
        response = requests.get(row["image"]["src"], timeout=60)
        response.raise_for_status()
        (images / name).write_bytes(response.content)
        return name, {"row_idx": record["row_idx"], "html": "".join(row["html_with_text"])}

    with ThreadPoolExecutor(max_workers=4) as pool:
        tables = {}
        for offset in range(0, count, 16):
            length = min(16, count - offset)
            response = requests.get(
                f"{viewer}/rows", params={**args, "offset": offset, "length": length}, timeout=60
            )
            response.raise_for_status()
            rows = response.json()["rows"]
            if len(rows) != length or any("html_with_text" in row["truncated_cells"] for row in rows):
                raise RuntimeError(f"incomplete crop data at test offset {offset}")
            tables.update(pool.map(save, rows))
    if len(tables) != count:
        raise RuntimeError("duplicate filenames in structure subset")
    dump(tables, out / "crops.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--pages", type=int, default=100)
    parser.add_argument("--crops", type=int, default=32)
    args = parser.parse_args()
    if min(args.pages, args.crops) < 0:
        parser.error("sample counts must be non-negative")
    if args.pages and (
        not (args.out / "pages.json").exists()
        or len(json.loads((args.out / "pages.json").read_text())) != args.pages
    ):
        detection(args.out, args.pages)
    if args.crops and (
        not (args.out / "crops.json").exists()
        or len(json.loads((args.out / "crops.json").read_text())) != args.crops
    ):
        structure(args.out, args.crops)


if __name__ == "__main__":
    main()
