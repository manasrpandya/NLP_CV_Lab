import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from labcore import dump, load, seed_all
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from har.constants import nframes, sweep
from har.data import midpoint
from har.metrics import score, small
from har.models import deployable, models


def vote(logits):
    picks = nn.functional.one_hot(logits.argmax(-1), num_classes=logits.size(-1))
    return picks.sum(dim=1) + 0.5 * logits.softmax(dim=-1).mean(dim=1)


def load_fold(path):
    with np.load(path) as z:
        return torch.from_numpy(z["x"]), torch.from_numpy(z["y"])


def fit(key, train, val):
    seed_all(9)
    mdl = models[key]()
    gen = torch.Generator().manual_seed(9)
    opt = torch.optim.AdamW(mdl.parameters(), lr=0.001, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(*train), batch_size=32, shuffle=True, generator=gen)
    history = []
    best, state = (-1, -float("inf")), None
    for _ in range(30):
        mdl.train()
        for x, y in dl:
            if key == "frame":
                pred, tgt = mdl(x).flatten(0, 1), y.repeat_interleave(nframes)
            else:
                k = (1, 2, 4, 8, 8, 8)[int(torch.randint(6, (), generator=gen))]
                ids = torch.randperm(nframes, generator=gen)[:k].sort().values
                pred, tgt = mdl(x[:, ids]), y
            loss = loss_fn(pred, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        mdl.eval()
        with torch.no_grad():
            x, y = val
            logits = mdl(x)
            if key == "frame":
                logits = vote(logits)
            acc = (logits.argmax(-1) == y).float().mean().item()
            loss = loss_fn(logits, y).item()
        history.append({"top1": acc, "loss": loss})
        if (acc, -loss) > best:
            best = (acc, -loss)
            state = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
            ep = len(history)
    mdl.load_state_dict(state)
    return mdl, {"epoch": ep, "params": sum(p.numel() for p in mdl.parameters()), "history": history}


@torch.no_grad()
def evaluate(mdl, test, key, encoder_ms):
    x, y = test
    out = {}
    for k in (1,) if key == "frame" else sweep:
        sub = x.reshape(-1, 1, x.size(-1)) if key == "frame" else x[:, midpoint(nframes, k)]

        def call(z):
            logits = mdl(z)
            if key == "vote":
                return vote(logits)
            if key == "frame":
                return logits[:, 0]
            return logits

        call(sub[:1])
        vals = []
        for j in midpoint(len(sub), 96):
            t = perf_counter()
            call(sub[j : j + 1])
            vals.append(1e3 * (perf_counter() - t))
        head_ms = float(np.median(vals))
        r = score(
            call(sub).numpy(),
            y.repeat_interleave(nframes).numpy() if key == "frame" else y.numpy(),
            encoder_ms[str(k)] + head_ms,
        )
        out[str(k)] = {**r, "head_ms": head_ms}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, default=Path("runs/features"))
    p.add_argument("--out", type=Path, default=Path("runs/trained"))
    args = p.parse_args()
    ds = {k: load_fold(args.features / f"{k}.npz") for k in ("train", "val", "test")}
    enc = load(args.features / "encoder.json")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    methods, sweeps, runs = {}, {}, {}
    for key in models:
        path = args.out / f"{key}.pt"
        log = args.out / f"{key}.json"
        if path.exists() and log.exists():
            mdl = models[key]().eval()
            mdl.load_state_dict(torch.load(path, weights_only=True))
            run = load(log)
        else:
            mdl, run = fit(key, ds["train"], ds["val"])
            torch.save(mdl.state_dict(), path)
            dump(run, log)
        runs[key] = run
        print(f"{key}: selected epoch {run['epoch']}", flush=True)
        for method in ("frame", "vote") if key == "frame" else (key,):
            res = evaluate(mdl, ds["test"], method, enc["encoder_ms"])
            methods[method] = res["1" if method == "frame" else str(nframes)]
            if method != "frame":
                sweeps[method] = {k: small(r) for k, r in res.items()}
    best = max(
        deployable,
        key=lambda k: (
            runs[k]["history"][runs[k]["epoch"] - 1]["top1"],
            -runs[k]["history"][runs[k]["epoch"] - 1]["loss"],
        ),
    )
    dump(
        {
            "counts": {k: len(v[1]) for k, v in ds.items()},
            "runs": runs,
            "methods": methods,
            "frame_sweep": sweeps,
            "best": best,
            **enc,
        },
        args.out / "summary.json",
    )


if __name__ == "__main__":
    main()
