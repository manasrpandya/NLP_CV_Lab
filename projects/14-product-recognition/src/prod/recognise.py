import argparse
import os

import numpy as np
import torch
from labcore import seed_all
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms as T

from .data import fields, image, read, root, square
from .models import Probe, mobile

clip_repo = "openai/clip-vit-base-patch32"
mobile_size = 160
mobile_mean = (0.485, 0.456, 0.406)
mobile_std = (0.229, 0.224, 0.225)
prompts = (
    ("a fashion catalogue photo in the {} category", "a photo of {}"),
    ("a studio photograph of {}", "a product photo of {}"),
    ("a {} coloured fashion product", "a photo of a {} item"),
    ("a fashion product for {}", "a product marketed to {}"),
    ("a fashion product for {} use", "a photo of an item in {} style"),
)


class Images(Dataset):
    def __init__(self, rows, aug):
        self.rows = rows
        self.tf = T.Compose(
            [
                T.Resize((mobile_size, mobile_size), antialias=True),
                *([T.RandomHorizontalFlip()] if aug else []),
                T.ToTensor(),
                T.Normalize(mobile_mean, mobile_std),
            ]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return self.tf(square(image(row))), torch.tensor(row[2])


def targets(folds):
    return [torch.tensor([row[2] for row in rows]) for rows in folds]


def encode(folds, labels, dev):
    from transformers import AutoTokenizer, CLIPImageProcessor, CLIPModel

    mdl = CLIPModel.from_pretrained(clip_repo, attn_implementation="sdpa").eval().to(dev)
    proc = CLIPImageProcessor.from_pretrained(clip_repo)
    tok = AutoTokenizer.from_pretrained(clip_repo)
    embeddings = []
    weights = []
    use_amp = dev.type == "cuda"
    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
        for f, rows in enumerate(folds):
            feats = []
            for i in range(0, len(rows), 96):
                ims = [square(image(row)) for row in rows[i : i + 96]]
                x = proc(images=ims, return_tensors="pt").pixel_values.to(dev)
                feats.append(F.normalize(mdl.get_image_features(pixel_values=x).float()).cpu())
            embeddings.append(torch.cat(feats))
            print(f"encoded fold {f}: {len(rows)}", flush=True)
        for group, templates in zip(labels, prompts, strict=True):
            texts = [p.format(s) for s in group for p in templates]
            tokens = tok(texts, padding=True, return_tensors="pt").to(dev)
            x = F.normalize(mdl.get_text_features(**tokens).float())
            weights.append(F.normalize(x.reshape(len(group), len(templates), -1).mean(1)).cpu())
    return embeddings, torch.cat(weights)


def predict(mdl, dl, dev):
    mdl.eval()
    with torch.inference_mode():
        return torch.cat([mdl(x.to(dev)).float().cpu() for x, _ in dl])


def fit(mdl, train, val, sizes, dev, epochs, lr, name):
    mdl.to(dev)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    val_y = torch.cat([y for _, y in val])
    best_score = -1
    best = None
    for ep in range(epochs):
        mdl.train()
        for x, y in train:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            logits = mdl(x).split(sizes, dim=1)
            loss = torch.stack([F.cross_entropy(p, t) for p, t in zip(logits, y.T, strict=True)]).mean()
            loss.backward()
            opt.step()
        sch.step()
        score = accuracy(predict(mdl, val, dev), val_y, sizes)
        mean = np.mean([group["top1"] for group in score.values()])
        if mean > best_score:
            best_score = mean
            best = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        print(f"{name} {ep + 1}/{epochs}: validation mean {mean:.4f}", flush=True)
    mdl.load_state_dict(best)
    return mdl


def accuracy(logits, y, sizes):
    out = {}
    for key, p, t in zip(fields, logits.split(sizes, dim=1), y.T, strict=True):
        order = p.argsort(dim=1, descending=True)
        out[key] = {
            "top1": (order[:, 0] == t).float().mean().item(),
            "top5": (order[:, :5] == t[:, None]).any(dim=1).float().mean().item(),
        }
    return out


def guesses(logits, sizes):
    return torch.stack([p.argmax(dim=1) for p in logits.split(sizes, dim=1)], dim=1)


def temperatures(logits, y, sizes):
    grid = torch.logspace(-1, 1, 81)
    return [
        float(min(grid, key=lambda temp: F.cross_entropy(p / temp, t)))
        for p, t in zip(logits.split(sizes, dim=1), y.T, strict=True)
    ]


def retrieval(train, test, y_train, y_test):
    scores = test @ train.T
    relevant = (y_test[:, 1:2] == y_train[:, 1]) & (y_test[:, 2:3] == y_train[:, 2])
    eligible = relevant.any(dim=1)
    rank = scores.topk(10, dim=1).indices
    found = relevant.gather(1, rank)[eligible]
    denominator = relevant.sum(1)[eligible]
    return {
        "eligible": int(eligible.sum()),
        **{f"recall@{k}": (found[:, :k].sum(1) / denominator).mean().item() for k in (1, 4, 10)},
        **{f"hit@{k}": found[:, :k].any(1).float().mean().item() for k in (1, 4, 10)},
    }


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run(stage):
    seed_all(14)
    torch.set_num_threads(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root.mkdir(exist_ok=True)
    folds, labels = read()
    sizes = [len(group) for group in labels]
    y = targets(folds)
    print(f"{dev}: {[len(rows) for rows in folds]} images, {sizes} labels", flush=True)
    if stage == "clip":
        path = root / "clip.pt"
        if not path.exists():
            feats, w = encode(folds, labels, dev)
            save({"feats": feats, "weights": w}, path)
        return
    if stage == "probe":
        data = torch.load(root / "clip.pt")
        feats = data["feats"]
        loaders = [
            DataLoader(TensorDataset(x, t), batch_size=128, shuffle=i == 0)
            for i, (x, t) in enumerate(zip(feats, y, strict=True))
        ]
        mdl = fit(Probe(sizes), *loaders[:2], sizes, dev, 35, 0.015, stage)
        logits = [predict(mdl, dl, dev) for dl in loaders[1:]]
        zero = [100 * x @ data["weights"].T for x in feats[1:]]
        save(
            {
                "model": mdl.cpu().state_dict(),
                "logits": logits,
                "zero_logits": zero,
                "metrics": accuracy(logits[-1], y[-1], sizes),
                "zero": accuracy(zero[-1], y[-1], sizes),
                "temperature": temperatures(logits[0], y[1], sizes),
                "zero_temperature": temperatures(zero[0], y[1], sizes),
                "retrieval": retrieval(feats[0], feats[-1], y[0], y[-1]),
            },
            root / "probe.pt",
        )
    else:
        loaders = [
            DataLoader(Images(rows, i == 0), batch_size=64, shuffle=i == 0, num_workers=2)
            for i, rows in enumerate(folds)
        ]
        mdl = fit(mobile(sizes), *loaders[:2], sizes, dev, 12, 0.001, stage)
        logits = [predict(mdl, dl, dev) for dl in loaders[1:]]
        save(
            {
                "model": mdl.cpu().state_dict(),
                "logits": logits,
                "metrics": accuracy(logits[-1], y[-1], sizes),
                "temperature": temperatures(logits[0], y[1], sizes),
            },
            root / "mobile.pt",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("clip", "probe", "mobile"))
    run(p.parse_args().stage)
