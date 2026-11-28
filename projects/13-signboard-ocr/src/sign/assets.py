import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import yaml
from huggingface_hub import hf_hub_download

data = Path("data")
models = {
    "det": ("PP-OCRv5_mobile_det", "e6f4fa85f00e168c862bc462aebca69eef9b3d3d"),
    "en": ("en_PP-OCRv5_mobile_rec", "3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b"),
    "hi": ("devanagari_PP-OCRv5_mobile_rec", "251aec19e36739540d35e2cc943f6aa7503b98e5"),
}
datasets = {
    "en": ("dlxjj/ICDAR2015", "58ed0792a6cd437674036f21ad0488354eda4387"),
    "hi": ("darknight054/indicstr12-full", "b3c56200ac503d3b625204ca8c2dd6ebc4d07e09"),
}


def ocr_path(key, filename):
    model, rev = models[key]
    return Path(hf_hub_download(f"PaddlePaddle/{model}_onnx", filename, revision=rev))


def labels(key):
    cfg = yaml.safe_load(ocr_path(key, "inference.yml").read_text())
    post = cfg["PostProcess"]
    return ["", *post["character_dict"], *([" "] if post.get("use_space_char", True) else [])]


def dataset_path(key, filename):
    repo, rev = datasets[key]
    return Path(hf_hub_download(repo, filename, revision=rev, repo_type="dataset"))


def tessdata():
    root = data / "tessdata"
    root.mkdir(parents=True, exist_ok=True)
    for lang in ("eng", "hin", "osd"):
        dst = root / f"{lang}.traineddata"
        if not dst.exists():
            url = f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/{dst.name}"
            with urlopen(url, timeout=60) as res, NamedTemporaryFile(dir=root, delete=False) as out:
                out.write(res.read())
            Path(out.name).replace(dst)
    return root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--web", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(ocr_path, key, "inference.onnx") for key in models]
        jobs += [
            pool.submit(dataset_path, "en", "ch4_test_images.zip"),
            pool.submit(dataset_path, "en", "Challenge4_Test_Task1_GT.zip"),
            pool.submit(dataset_path, "hi", "hindi/test-00000-of-00001.parquet"),
            pool.submit(tessdata),
        ]
        for job in jobs:
            print(job.result())
    if args.web:
        args.web.write_text(json.dumps({key: labels(key) for key in ("en", "hi")}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
