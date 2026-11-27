import argparse
import os
from pathlib import Path

import sentencepiece as spm
import torch
from labcore import dev, dump, seed_all
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from mt.data import bos, eos, norm, pad, read
from mt.models import build

marian = "Helsinki-NLP/opus-mt-en-hi"


def encode(tok, s, limit=96):
    return tok.encode(norm(s))[: limit - 1] + [eos]


def scratch_batch(tok, rows):
    x, y = zip(*rows, strict=True)
    xx = [torch.tensor(encode(tok, s)) for s in x]
    yy = [torch.tensor([bos] + encode(tok, s, 95)) for s in y]
    return tuple(nn.utils.rnn.pad_sequence(z, batch_first=True, padding_value=pad) for z in (xx, yy))


def marian_batch(tok, rows):
    x, y = zip(*rows, strict=True)
    return tok(
        list(x), text_target=list(y), padding=True, truncation=True, max_length=96, return_tensors="pt"
    )


def run(args):
    seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = dev()
    args.out.mkdir(parents=True, exist_ok=True)
    scratch = args.kind != "tuned"
    if scratch:
        tok = spm.SentencePieceProcessor(model_file=str(args.data / "shared.model"))
        mdl = build(args.kind, tok.vocab_size(), args.width)
    else:
        tok = AutoTokenizer.from_pretrained(args.base)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(args.base)
        if not args.full:
            mdl.requires_grad_(False)
            mdl.model.decoder.layers[-1].requires_grad_(True)
    mdl.to(device)
    train = read(args.data / "train.jsonl")
    if args.n:
        train = train[: args.n]
    val = read(args.data / "validation.jsonl")
    batch = scratch_batch if scratch else marian_batch

    def batches(rows, shuffle):
        return DataLoader(rows, batch_size=args.batch, shuffle=shuffle, collate_fn=lambda x: batch(tok, x))

    dl = batches(train, True)
    vl = batches(val, False)
    opt = torch.optim.AdamW((p for p in mdl.parameters() if p.requires_grad), lr=args.lr)
    start, best, hist = 0, float("inf"), []
    latest = args.out / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device)
        mdl.load_state_dict(ck["mdl"])
        opt.load_state_dict(ck["opt"])
        start, best, hist = ck["epoch"], ck["best"], ck["history"]

    def loss(batch):
        if scratch:
            x, y = (t.to(device) for t in batch)
            labels = y[:, 1:]
            logits = mdl(x, y[:, :-1])
            return nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=pad)
        batch = batch.to(device)
        batch.labels[batch.labels == tok.pad_token_id] = -100
        return mdl(**batch, use_cache=False).loss

    for epoch in range(start, args.epochs):
        seed_all(args.seed + epoch)
        mdl.train()
        total = 0
        for i, b in enumerate(dl):
            opt.zero_grad(set_to_none=True)
            l = loss(b)
            l.backward()
            nn.utils.clip_grad_norm_(mdl.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += l.item()
            if (i + 1) % 100 == 0:
                print(f"epoch {epoch + 1} step {i + 1}/{len(dl)} loss {total / (i + 1):.3f}", flush=True)
        mdl.eval()
        with torch.no_grad():
            valid = sum(loss(b).item() for b in vl) / len(vl)
        hist.append({"train": total / len(dl), "validation": valid})
        print(f"{args.kind} epoch {epoch + 1}: {hist[-1]}", flush=True)
        if valid < best:
            best = valid
            if scratch:
                torch.save({"mdl": mdl.state_dict(), "width": args.width}, args.out / "best.pt")
            else:
                mdl.save_pretrained(args.out / "best")
                tok.save_pretrained(args.out / "best")
        tmp = latest.with_suffix(".tmp")
        torch.save(
            {
                "mdl": mdl.state_dict(),
                "opt": opt.state_dict(),
                "epoch": epoch + 1,
                "best": best,
                "history": hist,
            },
            tmp,
        )
        os.replace(tmp, latest)
        dump(
            {
                "history": hist,
                "best": best,
                "train_pairs": len(train),
                "device": str(device),
                "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            },
            args.out / "train.json",
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["gru", "transformer", "tuned"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--n", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--base", default=marian)
    args = ap.parse_args()
    args.out = args.out or Path("runs") / args.kind
    args.lr = args.lr or (2e-5 if args.kind == "tuned" else 4e-4)
    run(args)


if __name__ == "__main__":
    main()
