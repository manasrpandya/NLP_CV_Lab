import argparse
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from labcore import dump, seed_all
from tqdm import tqdm
from transformers import Adafactor, get_linear_schedule_with_warmup

from gec.data import files, train_val
from gec.models import correct_batch, detect_batch, detector, load_model, pretrained


def batches(rows, bs, rng=None):
    rows = list(rows)
    if rng is not None:
        rng.shuffle(rows)
    for start in range(0, len(rows), bs * 24):
        pool = sorted(rows[start : start + bs * 24], key=lambda r: len(r.words))
        groups = [pool[i : i + bs] for i in range(0, len(pool), bs)]
        if rng is not None:
            rng.shuffle(groups)
        yield from groups


def train(args):
    seed_all(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    train_path, _ = files()
    train_rows, val_rows = train_val(train_path, args.n, args.seed)
    name = args.model or (detector if args.task == "detect" else pretrained)
    tok, mdl = load_model(name, args.task, args.device)
    enc = detect_batch if args.task == "detect" else correct_batch
    opt = Adafactor(mdl.parameters(), lr=args.lr, scale_parameter=False, relative_step=False)
    steps = math.ceil(len(train_rows) / args.bs) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, min(150, steps // 12), steps)
    amp = args.device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    out = Path(args.out or f"runs/{args.task}")
    out.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out)
    history, best = [], float("inf")
    clock = time.monotonic()
    rng = random.Random(args.seed)

    for epoch in range(args.epochs):
        mdl.train()
        losses = []
        iterator = batches(train_rows, args.bs, rng)
        for batch in tqdm(iterator, total=math.ceil(len(train_rows) / args.bs), desc=f"epoch {epoch + 1}"):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext():
                loss = mdl(**enc(tok, batch).to(args.device)).loss
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite loss at epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sch.step()
            losses.append(loss.item())
        mdl.eval()
        loss_sum = count = 0
        with torch.inference_mode():
            for batch in batches(val_rows, args.bs):
                inputs = enc(tok, batch).to(args.device)
                n = (inputs.labels != -100).sum().item()
                loss_sum += mdl(**inputs).loss.item() * n
                count += n
        val_loss = loss_sum / count
        history.append({"epoch": epoch + 1, "train_loss": sum(losses) / len(losses), "val_loss": val_loss})
        print(history[-1], flush=True)
        if val_loss < best:
            best = val_loss
            mdl.save_pretrained(out)
        dump(
            {
                "task": args.task,
                "base": name,
                "train": len(train_rows),
                "validation": len(val_rows),
                "seed": args.seed,
                "batch": args.bs,
                "lr": args.lr,
                "device": args.device,
                "precision": "bf16 autocast" if amp else "fp32",
                "seconds": round(time.monotonic() - clock),
                "vram_mib": round(torch.cuda.max_memory_reserved() / 2**20) if args.device == "cuda" else 0,
                "epochs": history,
            },
            out / "train.json",
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["detect", "correct"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--model")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.lr is None:
        args.lr = 4e-4 if args.task == "detect" else 1e-4
    train(args)


if __name__ == "__main__":
    main()
