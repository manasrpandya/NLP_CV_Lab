import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from labcore import dev, dump, seed_all
from torch.utils.data import DataLoader

from lmk.data import Faces, here, root, split_idx
from lmk.metrics import point_errors, scores
from lmk.model import HeatmapNet, decode, loss


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(p)


@torch.inference_mode()
def validate(mdl, dl, device):
    mdl.eval()
    err = []
    for im, xy in dl:
        logits = mdl(im.to(device, non_blocking=True))
        pred = decode(logits.cpu().numpy())
        err.extend(point_errors(pred, xy.numpy()).mean(axis=-1))
    return scores(np.asarray(err))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--out", type=Path, default=here / "ckpt")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--disjoint", action="store_true")
    a = ap.parse_args()
    seed_all(a.seed)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    device = dev()
    amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = amp
    with np.load(root / "train.npz") as b:
        ims, xy, names = b["ims"], b["xy"], b["names"]
    pool = np.arange(len(names))
    if a.disjoint:
        with np.load(root / "test.npz") as b:
            pool = pool[~np.isin(names, b["names"])]
    tr, va = (pool[idx] for idx in split_idx(names[pool], a.seed))
    train = DataLoader(
        Faces(ims, xy, tr, aug=True),
        batch_size=a.batch,
        shuffle=True,
        num_workers=a.workers,
        persistent_workers=a.workers > 0,
        pin_memory=amp,
    )
    val = DataLoader(Faces(ims, xy, va), batch_size=a.batch, pin_memory=amp)
    mdl = HeatmapNet(pretrained=not a.resume).to(device, memory_format=torch.channels_last)
    backbone = list(mdl.stem.parameters()) + list(mdl.layer2.parameters()) + list(mdl.layer3.parameters())
    head = list(mdl.top.parameters()) + list(mdl.mid.parameters()) + list(mdl.out.parameters())
    opt = torch.optim.AdamW([{"params": backbone, "lr": 0.00035}, {"params": head, "lr": 0.0012}])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.000025)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    a.out.mkdir(parents=True, exist_ok=True)
    last = a.out / "last.pt"
    hist = []
    best = float("inf")
    elapsed = 0
    if a.resume:
        state = torch.load(last, map_location=device)
        mdl.load_state_dict(state["mdl"])
        opt.load_state_dict(state["opt"])
        sch.load_state_dict(state["sch"])
        scaler.load_state_dict(state["scaler"])
        hist, best, elapsed = state["hist"], state["best"], state["sec"]
    start = time.perf_counter()
    print(f"{device}, {len(tr)} training / {len(va)} validation, batch {a.batch}", flush=True)
    for ep in range(len(hist), a.epochs):
        mdl.train()
        total = torch.zeros((), device=device)
        for im, xy in train:
            im = im.to(device, non_blocking=True, memory_format=torch.channels_last)
            xy = xy.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                err = loss(mdl(im), xy)
            scaler.scale(err).backward()
            scaler.step(opt)
            scaler.update()
            total += err.detach()
        sch.step()
        metrics = validate(mdl, val, device)
        row = {"epoch": ep + 1, "loss": float(total / len(train)), **metrics}
        hist.append(row)
        if metrics["nme"] < best:
            best = metrics["nme"]
            save(a.out / "best.pt", mdl.state_dict())
        sec = elapsed + time.perf_counter() - start
        save(
            last,
            dict(
                mdl=mdl.state_dict(),
                opt=opt.state_dict(),
                sch=sch.state_dict(),
                scaler=scaler.state_dict(),
                hist=hist,
                best=best,
                sec=sec,
            ),
        )
        dump(
            dict(
                rows=hist,
                sec=sec,
                seed=a.seed,
                batch=a.batch,
                n_train=len(tr),
                n_val=len(va),
                device=torch.cuda.get_device_name() if amp else str(device),
                peak_mib=torch.cuda.max_memory_reserved() / 2**20 if amp else 0,
                params=sum(p.numel() for p in mdl.parameters()),
            ),
            a.out / "train.json",
        )
        print(row, f"{sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
