import argparse
import json
import re
import xml.etree.ElementTree as et
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

repo = "kalyan1729/trafficmanagementdataset"
revision = "040637b2ba82b364a9f67d22c996102ae47693dd"
base = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/DETRAC"
image_root = "DETRAC-Images/DETRAC-Images"
classes = ("car", "bus", "truck", "van")
labels = {"car": 0, "bus": 1, "others": 2, "truck": 2, "van": 3}
size = (960, 540)
fps = 25
train = (20012, 39761, 40161, 40192, 40752, 40991)
valid = (40962, 40963)
test = (39361, 39501, 40701, 40763)
# evaluate a contiguous window on the source clock, with the same stride for all detectors
start = 101
end = 500
stride = 4
lines = {
    39361: ((0.05, 0.61), (0.95, 0.61)),
    39501: ((0.05, 0.49), (0.95, 0.49)),
    40701: ((0.5, 0.22), (0.5, 0.98)),
    40763: ((0.52, 0.26), (0.52, 0.95)),
}


def fetch(url, path):
    if path.exists():
        return
    for attempt in range(5):
        try:
            with urlopen(url, timeout=30) as res:
                content = res.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(content)
            tmp.replace(path)
            return
        except (HTTPError, URLError, TimeoutError) as exc:
            if attempt == 4 or getattr(exc, "code", None) in (401, 403, 404):
                raise
            sleep(2**attempt)


def box(el):
    x, y, w, h = (float(el.attrib[k]) for k in ("left", "top", "width", "height"))
    return [max(0, x), max(0, y), min(size[0], x + w), min(size[1], y + h)]


def read_xml(path):
    root = et.parse(path).getroot()
    frames = {}
    for frame in root.findall("frame"):
        objects = []
        for obj in frame.findall("target_list/target"):
            attr = obj.find("attribute").attrib
            rect = box(obj.find("box"))
            if rect[2] > rect[0] and rect[3] > rect[1]:
                objects.append(
                    {
                        "id": int(obj.attrib["id"]),
                        "cls": labels[attr["vehicle_type"]],
                        "box": rect,
                        "occ": max(
                            (
                                float(region.attrib["width"])
                                * float(region.attrib["height"])
                                / ((rect[2] - rect[0]) * (rect[3] - rect[1]))
                                for region in obj.findall("occlusion/region_overlap")
                            ),
                            default=0,
                        ),
                    }
                )
        frames[int(frame.attrib["num"])] = objects
    return (
        frames,
        [box(el) for el in root.findall("ignored_region/box")],
        root.find("sequence_attribute").attrib["sence_weather"],
    )


def img_path(root, seq, n):
    return root / str(seq) / f"img{n:05}.jpg"


def frame_ids(root, seq):
    path = root / str(seq) / "frames.json"
    return json.loads(path.read_text())


def remote_ids(seq):
    url = (
        f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/DETRAC/{image_root}/MVI_{seq}?limit=1000"
    )
    frames = []
    while url:
        with urlopen(url, timeout=30) as res:
            for item in json.load(res):
                match = re.search(r"/img(\d+)\.jpg$", item["path"])
                if match:
                    frames.append(int(match[1]))
            match = re.search(r'<([^>]+)>; rel="next"', res.headers.get("Link", ""))
            url = match[1] if match else None
    return sorted(frames)


def prepare(root, selected):
    for seq in selected:
        split = "Test" if seq in test else "Train"
        folder = f"DETRAC-{split}-Annotations-XML"
        fetch(f"{base}/{folder}/{folder}/MVI_{seq}.xml", root / str(seq) / "labels.xml")
        frames, _, weather = read_xml(root / str(seq) / "labels.xml")
        manifest = root / str(seq) / "frames.json"
        if manifest.exists():
            nums = frame_ids(root, seq)
        else:
            nums = [n for n in remote_ids(seq) if n in frames]
            if seq in test:
                nums = [n for n in nums if start <= n <= end]
            else:
                nums = nums[::7][:235]
            if not nums:
                raise ValueError(f"no frames for {seq}")
            manifest.write_text(json.dumps(nums))
        print(seq, weather, len(nums), flush=True)

        def get(n, seq=seq):
            path = img_path(root, seq, n)
            fetch(f"{base}/{image_root}/MVI_{seq}/{path.name}", path)

        with ThreadPoolExecutor(max_workers=12) as ex:
            list(ex.map(get, nums))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--split", choices=("train", "test", "all"), default="all")
    args = cli.parse_args()
    prepare(args.root, {"train": train + valid, "test": test, "all": train + valid + test}[args.split])
