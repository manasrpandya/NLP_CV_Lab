import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from labcore import dump, load

from lmk.data import here, root
from lmk.metrics import point_errors, scores
from lmk.model import HeatmapNet, decode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=here / "ckpt" / "disjoint" / "best.pt")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    mdl = HeatmapNet().eval().to(memory_format=torch.channels_last)
    mdl.load_state_dict(torch.load(a.checkpoint, map_location="cpu"))
    with np.load(root / "test.npz") as b:
        ims, xy, names, flags = (b[k] for k in ("ims", "xy", "names", "flags"))
    with np.load(root / "train.npz") as b:
        shared = np.isin(names, b["names"])
        overlaps = len(set(names) & set(b["names"]))
        removed = int(np.isin(b["names"], names).sum())
    with torch.inference_mode():
        pts = []
        for i in range(0, len(ims), 20):
            x = torch.from_numpy(ims[i : i + 20]).permute(0, 3, 1, 2)
            pts.append(decode(mdl(x).numpy()))
    alt = point_errors(np.concatenate(pts), xy).mean(-1)
    with np.load(here / "runs" / "predictions.npz") as b:
        orig = b["err_ours"].mean(-1)
    groups = dict(all=np.ones(len(xy), bool), shared=shared, unshared=~shared, pose=flags[:, 0])
    dump(
        dict(
            shared_photos=overlaps,
            removed_train_faces=removed,
            train=load(a.checkpoint.parent / "train.json"),
            standard={k: scores(orig[idx]) for k, idx in groups.items()},
            disjoint={k: scores(alt[idx]) for k, idx in groups.items()},
        ),
        here / "results" / "disjoint.json",
    )


if __name__ == "__main__":
    main()
