import argparse
from collections import Counter
from pathlib import Path

import torch
from labcore import dev, dump, seed_all
from torch.nn import functional as f
from tqdm import tqdm

from .clip import Encoder, Head, encode
from .data import read_split, seed
from .metrics import normalize, summarize


def targets(rows, labels):
    index = {label: i for i, label in enumerate(labels)}
    y = torch.zeros(len(rows), len(labels))
    for i, row in enumerate(rows):
        terms = Counter(normalize(x) for x in row["answers"])
        for term, count in terms.items():
            if term in index:
                y[i, index[term]] = count / len(row["answers"])
    return y


def features(root, cache, names, bs, device, kind):
    pending = [n for n in names if not (cache / f"{n}.pt").exists()]
    if pending:
        if kind == "q8":
            from .quantized import OnnxEncoder

            enc = OnnxEncoder()
        else:
            enc = Encoder(device)
        for name in pending:
            rows = read_split(root, name)
            x, q = encode(enc, root, rows, bs, show=tqdm)
            p = cache / f"{name}.pt"
            tmp = p.with_suffix(".tmp")
            torch.save((x, q, [r["id"] for r in rows]), tmp)
            tmp.replace(p)


def cached(root, cache, name):
    rows = read_split(root, name)
    x, q, ids = torch.load(cache / f"{name}.pt", weights_only=True)
    if ids != [r["id"] for r in rows]:
        raise ValueError(f"feature cache for {name} belongs to a different sample")
    return rows, x, q


def fit(root, cache, out, k, epochs):
    rows, x, q = cached(root, cache, "train")
    valid, vx, vq = cached(root, cache, "dev")
    counts = Counter(normalize(a) for r in rows for a in r["answers"])
    labels = [a for a, _ in counts.most_common(k + 1) if a][:k]
    y = targets(rows, labels)
    vy = targets(valid, labels)
    head = Head(len(labels))
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    bs = 256
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist = []
    best = -1
    sel = torch.where(y.sum(-1) > 0)[0]
    for ep in range(epochs):
        head.train()
        loss_sum = 0.0
        for ids in sel[torch.randperm(len(sel))].split(bs):
            logits = head(x[ids], q[ids])
            loss = -(y[ids] * f.log_softmax(logits, dim=-1)).sum() / y[ids].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(ids)
        sch.step()
        head.eval()
        with torch.no_grad():
            logits = head(vx, vq)
        preds = [labels[i] for i in logits.argmax(-1).tolist()]
        acc = summarize(valid, preds)["overall"]["acc"]
        hist.append({"epoch": ep + 1, "loss": loss_sum / len(sel), "dev_acc": acc})
        print(hist[-1], flush=True)
        if acc > best:
            best = acc
            torch.save(head.state_dict(), out / "head.pt")
    head.load_state_dict(torch.load(out / "head.pt", weights_only=True))
    head.eval()
    with torch.no_grad():
        logits = head(vx, vq)
        ts = torch.linspace(0.5, 3, 101)
        nll = [-(vy * f.log_softmax(logits / t, dim=-1)).sum() / vy.sum() for t in ts]
        head.temperature.copy_(ts[torch.stack(nll).argmin()])
    torch.save(head.state_dict(), out / "head.pt")
    dump(labels, out / "labels.json")
    dump(
        {
            "train_n": len(rows),
            "dev_n": len(valid),
            "labels": len(labels),
            "train_retained": len(sel) / len(rows),
            "train_vote_coverage": y.sum(-1).mean().item(),
            "dev_vote_coverage": vy.sum(-1).mean().item(),
            "temperature": head.temperature.item(),
            "selected_epoch": max(hist, key=lambda row: row["dev_acc"])["epoch"],
            "history": hist,
            "params": sum(p.numel() for p in head.parameters()),
        },
        out / "train.json",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--encoder", choices=("pytorch", "q8"), default="pytorch")
    p.add_argument("--k", type=int, default=384)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--features", action="store_true")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--splits", nargs="+", default=["train", "dev", "test", "vizwiz", "rephrased"])
    args = p.parse_args()
    seed_all(seed)
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "features"
    cache.mkdir(exist_ok=True)
    if args.features or not args.fit:
        features(args.data, cache, args.splits, args.bs, dev(), args.encoder)
    if args.fit or not args.features:
        fit(args.data, cache, args.out, args.k, args.epochs)


if __name__ == "__main__":
    main()
