import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from labcore import dev, dump, seed_all
from torch.utils.data import DataLoader, Dataset

from veh.data import frame_ids, img_path, read_xml, size, train, valid
from veh.detector import model, pixels


class Traffic(Dataset):
    def __init__(self, root, seqs, augment=False):
        self.rows = []
        self.augment = augment
        for seq in seqs:
            frames, _, _ = read_xml(root / str(seq) / "labels.xml")
            self.rows.extend((img_path(root, seq, n), frames[n]) for n in frame_ids(root, seq))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, objects = self.rows[i]
        im = cv2.imread(str(path))
        boxes = np.asarray([o["box"] for o in objects], dtype=np.float32).reshape(-1, 4) / (*size, *size)
        if self.augment and np.random.rand() < 0.5:
            im = cv2.flip(im, 1)
            boxes[:, [0, 2]] = 1 - boxes[:, [2, 0]]
        xy = (boxes[:, :2] + boxes[:, 2:]) / 2
        wh = boxes[:, 2:] - boxes[:, :2]
        target = {
            "boxes": torch.tensor(np.concatenate([xy, wh], axis=1), dtype=torch.float32),
            "class_labels": torch.tensor([o["cls"] for o in objects], dtype=torch.int64),
        }
        return torch.from_numpy(pixels(im)), target


def batch(rows):
    ims, targets = zip(*rows)
    return torch.stack(ims), list(targets)


def run(args):
    seed_all(10)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    device = dev()
    mdl = model(pretrained=False).to(device)
    mdl.model.backbone.requires_grad_(False)
    opt = torch.optim.AdamW((p for p in mdl.parameters() if p.requires_grad), lr=args.lr)
    dl = DataLoader(Traffic(args.root, train, augment=True), args.bs, shuffle=True, collate_fn=batch)
    vl = DataLoader(Traffic(args.root, valid), args.bs, collate_fn=batch)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr / 10)
    history = []
    best = float("inf")
    args.out.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epochs):
        mdl.train()
        mdl.model.backbone.eval()
        losses = []
        for i, (x, y) in enumerate(dl):
            opt.zero_grad(set_to_none=True)
            y = [{k: v.to(device) for k, v in t.items()} for t in y]
            loss = mdl(x.to(device), labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
            if i % 50 == 0:
                print(f"epoch {ep + 1} batch {i}/{len(dl)} loss {loss.item():.3f}", flush=True)
        mdl.eval()
        with torch.no_grad():
            vloss = float(
                np.mean(
                    [
                        mdl(
                            x.to(device), labels=[{k: v.to(device) for k, v in t.items()} for t in y]
                        ).loss.item()
                        for x, y in vl
                    ]
                )
            )
        sch.step()
        row = {"epoch": ep + 1, "loss": float(np.mean(losses)), "val_loss": vloss}
        history.append(row)
        print(row, flush=True)
        if vloss < best:
            best = vloss
            path = args.out / "best.pt"
            tmp = path.with_suffix(".part")
            torch.save(mdl.state_dict(), tmp)
            tmp.replace(path)
        dump(history, args.out / "train.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, default=Path("runs"))
    cli.add_argument("--epochs", type=int, default=5)
    cli.add_argument("--bs", type=int, default=4)
    cli.add_argument("--lr", type=float, default=0.00015)
    run(cli.parse_args())
