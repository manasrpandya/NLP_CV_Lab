import argparse
import json
import math
from pathlib import Path

import torch
from labcore import seed_all
from torch import nn
from torch.utils.data import DataLoader

from cap.data import Captions, Images, rows, vocab
from cap.model import CnnLstm, encoder_id, make_vit


@torch.inference_mode()
def cache(mdl, images, p, device, workers):
    if p.exists():
        return torch.load(p, weights_only=True)
    batches = []
    for x in DataLoader(images, batch_size=64, num_workers=workers):
        batches.append(mdl.encoder(x.to(device)).last_hidden_state.half().cpu())
    feats = torch.cat(batches)
    torch.save(feats, p)
    return feats


def epoch(mdl, loader, opt, device, use_amp):
    train = opt is not None
    mdl.train(train)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0, reduction="sum")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total, tokens = 0, 0
    with torch.set_grad_enabled(train):
        for im, seq in loader:
            im = im.to(device, dtype=torch.float32)
            seq = seq.to(device)
            count = seq[:, 1:].ne(0).sum().item()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if isinstance(mdl, CnnLstm):
                    logits = mdl(im, seq[:, :-1])
                else:
                    logits = mdl(seq[:, :-1], encoder_hidden_states=im, use_cache=False).logits
                loss = loss_fn(logits.flatten(0, 1), seq[:, 1:].reshape(-1))
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss / count).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(mdl.parameters(), 1)
                scaler.step(opt)
                scaler.update()
            total += loss.item()
            tokens += count
    return total / tokens


def run(args):
    seed_all(args.seed)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    train = rows(args.data, "train", args.train_limit, args.seed)
    val = rows(args.data, "val", args.val_limit, args.seed)
    words = vocab(train)
    (args.out / "words.json").write_text(json.dumps(words))
    scratch = args.kind == "cnn"
    model = (CnnLstm(len(words)) if scratch else make_vit(len(words), args.encoder)).to(device)
    net = model if scratch else model.decoder
    loaders = []
    for split, samples in [("train", train), ("val", val)]:
        x = Images(args.data, samples, size=96 if scratch else 224)
        if not scratch:
            p = args.data / f"vit-{split}-{len(samples)}-{args.seed}.pt"
            x = cache(model, x, p, device, args.workers)
        ds = Captions(x, samples, words)
        loaders.append(
            DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=split == "train",
                num_workers=args.workers if scratch else 0,
                generator=torch.Generator().manual_seed(args.seed),
            )
        )
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.08)
    resume = args.out / "last.pt"
    history = []
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location=device)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sch.load_state_dict(state["sch"])
        history = state["history"]
    best = min((r["val_loss"] for r in history), default=math.inf)
    stats = {
        "kind": args.kind,
        "seed": args.seed,
        "train_images": len(train),
        "val_images": len(val),
        "params": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in net.parameters()),
        "device": str(device),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "epochs": history,
    }
    for ep in range(len(history), args.epochs):
        loaders[0].generator.manual_seed(args.seed + ep)
        tr = epoch(net, loaders[0], opt, device, device.type == "cuda")
        va = epoch(net, loaders[1], None, device, device.type == "cuda")
        if not math.isfinite(tr) or not math.isfinite(va):
            raise ValueError(f"non-finite loss: {tr}, {va}")
        sch.step()
        row = {"epoch": ep + 1, "train_loss": tr, "val_loss": va}
        history.append(row)
        print(row, flush=True)
        if va < best:
            best = va
            if scratch:
                torch.save({"n": len(words), "model": net.state_dict()}, args.out / "best.pt")
            else:
                model.save_pretrained(args.out)
        tmp = resume.with_suffix(".tmp")
        torch.save(
            {"model": net.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "history": history},
            tmp,
        )
        tmp.replace(resume)
        (args.out / "train.json").write_text(json.dumps(stats, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["cnn", "vit"])
    p.add_argument("--data", type=Path, default=Path("data/flickr8k"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--encoder", default=encoder_id)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
