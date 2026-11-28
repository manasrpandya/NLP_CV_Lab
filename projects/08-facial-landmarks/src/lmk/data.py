import argparse
import json
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np

here = Path(__file__).resolve().parents[2]
root = here / "data"
size = 128
pad = 1.25
attrs = ("pose", "expression", "illumination", "makeup", "occlusion", "blur")
flip = np.array(
    [
        *range(32, -1, -1),
        46,
        45,
        44,
        43,
        42,
        50,
        49,
        48,
        47,
        37,
        36,
        35,
        34,
        33,
        41,
        40,
        39,
        38,
        51,
        52,
        53,
        54,
        59,
        58,
        57,
        56,
        55,
        72,
        71,
        70,
        69,
        68,
        75,
        74,
        73,
        64,
        63,
        62,
        61,
        60,
        67,
        66,
        65,
        82,
        81,
        80,
        79,
        78,
        77,
        76,
        87,
        86,
        85,
        84,
        83,
        92,
        91,
        90,
        89,
        88,
        95,
        94,
        93,
        97,
        96,
    ]
)
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
wider = "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data"
wflw = "https://download.openmmlab.com/mmpose/datasets/wflw_annotations.tar"
cew = (
    "https://drive.usercontent.google.com/download"
    "?id=1FcRw251WxGKwT6Dt9ncP-1TbW6h445W5&export=download&confirm=t"
)


def fetch(url, p):
    p = Path(p)
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        print("download", p.name, flush=True)
        urlretrieve(url, tmp)
        tmp.replace(p)
    return p


def square(box, scale=pad):
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * scale
    return (x1 + x2 - side) / 2, (y1 + y2 - side) / 2, side


def crop(im, frame, n=size):
    x, y, side = frame
    a = n / side
    m = np.array([[a, 0, -a * x - 0.5], [0, a, -a * y - 0.5]])
    return cv2.warpAffine(im, m, (n, n))


def annotations(split):
    split = "largepose" if split == "pose" else split
    suffix = split if split in ("train", "test") else f"test_{split}"
    d = json.loads((root / "annotations" / f"face_landmarks_wflw_{suffix}.json").read_text())
    names = {i["id"]: i["file_name"] for i in d["images"]}
    return [(names[a["image_id"]], a) for a in d["annotations"]]


def key(name, ann):
    return name, tuple(ann["keypoints"][:6])


def indexes():
    paths = [root / f"WIDER_{s}.zip" for s in ("train", "val", "test")]
    banks = [zipfile.ZipFile(p) for p in paths if zipfile.is_zipfile(p)]
    images = {}
    for bank in banks:
        for member in bank.namelist():
            if member.endswith(".jpg") and "/images/" in member:
                images[member.split("/images/", 1)[1]] = bank, member
    return banks, images


def image(name, images):
    raw = root / "WFLW_images" / name
    if raw.is_file():
        im = cv2.imread(str(raw))
    else:
        bank, member = images[name]
        im = cv2.imdecode(np.frombuffer(bank.read(member), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"cannot decode {name}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def annotation_box(box, xy, shape):
    x, y, w, h = box
    lo = np.array([x, y])
    hi = lo + [w, h]
    size = np.array(shape[:2][::-1])
    xy_lo, xy_hi = xy.min(axis=0), xy.max(axis=0)
    # the converted annotation archive clips some portrait boxes at the wrong height
    invalid = (hi <= lo) | (lo > size) | (hi < 0) | (xy_lo < lo - 0.01) | (xy_hi > hi + 0.01)
    return np.r_[np.where(invalid, xy_lo, lo), np.where(invalid, xy_hi, hi)], invalid.any()


def prepare(rebuild=False):
    if not (root / "annotations" / "face_landmarks_wflw_test.json").is_file():
        with tarfile.open(fetch(wflw, root / "wflw_annotations.tar")) as tar:
            tar.extractall(root, filter="data")
    missing = {name for split in ("train", "test") for name, _ in annotations(split)}
    for split in ("train", "val", "test"):
        banks, images = indexes()
        missing = {n for n in missing if n not in images and not (root / "WFLW_images" / n).is_file()}
        for bank in banks:
            bank.close()
        if not missing:
            break
        fetch(f"{wider}/WIDER_{split}.zip", root / f"WIDER_{split}.zip")

    banks, images = indexes()
    try:
        sub = [{key(name, ann) for name, ann in annotations(s)} for s in attrs]
        for split in ("train", "test"):
            out = root / f"{split}.npz"
            if out.exists() and not rebuild:
                continue
            ims, ys, names, flags, frames, boxes, repaired = [], [], [], [], [], [], []
            last_name = None
            for name, ann in annotations(split):
                if name != last_name:
                    im = image(name, images)
                    last_name = name
                xy = np.array(ann["keypoints"], np.float32).reshape(98, 3)[:, :2]
                box, fixed = annotation_box(ann["bbox"], xy, im.shape)
                frame = square(box)
                repaired.append(fixed)
                ims.append(crop(im, frame))
                ys.append((xy - np.array(frame[:2], np.float32)) / frame[2])
                frames.append(frame)
                boxes.append(box)
                names.append(name)
                flags.append([key(name, ann) in group for group in sub])
            tmp = out.with_suffix(".part")
            with tmp.open("wb") as fp:
                np.savez(
                    fp,
                    ims=ims,
                    xy=ys,
                    names=names,
                    flags=flags,
                    frames=frames,
                    boxes=boxes,
                    repaired=repaired,
                )
            tmp.replace(out)
            print(split, len(ims), np.sum(flags, axis=0), f"{sum(repaired)} box repairs", flush=True)
    finally:
        for bank in banks:
            bank.close()


def split_idx(names, seed=8):
    uniq = np.unique(names)
    rng = np.random.default_rng(seed)
    val = np.isin(names, rng.permutation(uniq)[: round(len(uniq) * 0.06)])
    return np.flatnonzero(~val), np.flatnonzero(val)


def augment(im, xy):
    n = im.shape[0]
    if np.random.rand() < 0.5:
        im = im[:, ::-1]
        xy = xy[flip] * [-1, 1] + [1, 0]
    a = np.random.uniform(-23, 23)
    s = np.random.uniform(0.80, 1.18)
    m = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), a, s)
    m[:, 2] += np.random.uniform(-0.085, 0.085, 2) * n
    xy = ((xy * n - 0.5) @ m[:, :2].T + m[:, 2] + 0.5) / n
    im = cv2.warpAffine(im, m, (n, n))
    if np.random.rand() < 0.18:
        im = cv2.GaussianBlur(im, (3, 3), 0.9)
    a = np.random.uniform(0.72, 1.24)
    b = np.random.uniform(-21, 21, (1, 1, 3))
    im = np.clip(im * a + b, 0, 255).astype(np.uint8)
    return im, xy.astype(np.float32)


class Faces:
    def __init__(self, ims, xy, idx, aug=False):
        self.ims, self.xy, self.idx, self.aug = ims, xy, idx, aug

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, idx):
        idx = self.idx[idx]
        im, xy = self.ims[idx], self.xy[idx]
        if self.aug:
            im, xy = augment(im, xy)
        return im.transpose(2, 0, 1).copy(), xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cew", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    if args.cew:
        import subprocess

        subprocess.run(["bsdtar", "-xf", str(fetch(cew, root / "cew-warped.rar"))], cwd=root, check=True)
    else:
        cv2.setNumThreads(1)
        prepare(args.rebuild)


if __name__ == "__main__":
    main()
