import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from labcore import dump, load, seed_all
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch.nn import functional as f

from mms.data import labels, seed
from mms.features import load_cache
from mms.model import Early, Fusion, Probe, clip_scale

names = {
    "text": "caption only",
    "image": "image only",
    "late": "equal late fusion",
    "late_tuned": "tuned late fusion",
    "early": "early CLIP fusion",
    "early_matched": "early fusion + RoBERTa",
    "gate": "gated fusion",
    "no_text": "gate, zero caption",
    "no_image": "gate, zero image",
}
classes = np.arange(len(labels))


def score(y, p):
    return float(f1_score(y, p, labels=classes, average="macro", zero_division=0))


def fit_probe(x, y, tr, va):
    best = -1
    for c in (0.001, 0.01, 0.1, 1, 10):
        for balance in (None, "balanced"):
            mdl = LogisticRegression(C=c, class_weight=balance, max_iter=1000).fit(x[tr], y[tr])
            s = score(y[va], mdl.predict(x[va]))
            if s > best:
                best = s
                win = mdl, {"c": c, "class_weight": balance, "val_macro_f1": s}
    mdl, cfg = win
    p = Probe(x.shape[1])
    with torch.no_grad():
        p.head.weight.copy_(torch.from_numpy(mdl.coef_))
        p.head.bias.copy_(torch.from_numpy(mdl.intercept_))
        z = p(x[va])
        temp = minimize_scalar(
            lambda t: float(f.cross_entropy(z / t, y[va])), bounds=(0.2, 5), method="bounded"
        ).x
    cfg["temperature"] = float(temp)
    return p, cfg


def fit_mlp(mdl, opt_params, xs, y, tr, va, gated=False):
    opt = torch.optim.AdamW(opt_params, lr=0.001, weight_decay=0.02)
    weight = (torch.bincount(y[tr]).float() / len(tr)).rsqrt()
    rng = torch.Generator().manual_seed(seed)
    best, epoch = -1, 0
    for ep in range(1, 61):
        mdl.train()
        for b in tr[torch.randperm(len(tr), generator=rng)].split(128):
            opt.zero_grad(set_to_none=True)
            z = mdl(*(x[b] for x in xs))
            loss = f.cross_entropy(z[2] if gated else z, y[b], weight=weight)
            if gated:
                loss = loss + 0.03 * (z[3] - 0.5).square().mean()
            loss.backward()
            opt.step()
        mdl.eval()
        with torch.no_grad():
            z = mdl(*(x[va] for x in xs))
            p = (z[2] if gated else z).argmax(dim=-1)
        s = score(y[va], p)
        if s > best:
            best, epoch, state = s, ep, deepcopy(mdl.state_dict())
        if ep - epoch >= 12:
            break
    mdl.load_state_dict(state)
    return {"epoch": epoch, "val_macro_f1": best}


def metrics(y, p, per_class=False):
    n = len(y)
    out = {"n": n, "accuracy": float((y == p).mean()) if n else None, "macro_f1": score(y, p) if n else None}
    if per_class:
        pr, rc, f1, support = precision_recall_fscore_support(y, p, labels=classes, zero_division=0)
        out["per_class"] = {
            k: {"precision": float(a), "recall": float(b), "f1": float(c), "support": int(d)}
            for k, a, b, c, d in zip(labels, pr, rc, f1, support)
        }
    return out


def paired_ci(y, p, q, groups, draws=2000):
    rng = np.random.default_rng(seed)
    by_group = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    hists = []
    for pred in (p, q):
        hists.append(np.stack([confusion_matrix(y[ids], pred[ids], labels=classes) for ids in by_group]))
    counts = rng.multinomial(len(by_group), np.ones(len(by_group)) / len(by_group), size=draws)
    means = []
    for h in hists:
        folds = (counts @ h.reshape(len(by_group), -1)).reshape(-1, 3, 3)
        den = folds.sum(axis=1) + folds.sum(axis=2)
        num = 2 * folds.diagonal(axis1=1, axis2=2)
        means.append(np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0).mean(axis=1))
    return np.quantile(means[0] - means[1], [0.025, 0.975]).tolist()


@torch.no_grad()
def evaluate(gate, early, matched, alpha, rows, xs, y, te):
    tt, ii, gg, w = gate(*xs)
    nt = gate(torch.zeros_like(xs[0]), xs[1], torch.zeros_like(xs[2]))[2]
    ni = gate(xs[0], torch.zeros_like(xs[1]), xs[2])[2]
    zz = {
        "text": tt,
        "image": ii,
        "late": (tt.softmax(-1) + ii.softmax(-1)) / 2,
        "late_tuned": alpha * tt + (1 - alpha) * ii,
        "early": early(*xs),
        "early_matched": matched(*xs),
        "gate": gg,
        "no_text": nt,
        "no_image": ni,
    }
    ps = {k: z.argmax(dim=-1).numpy() for k, z in zz.items()}
    y = y.numpy()
    agree = ps["text"] == ps["image"]
    annotated_agree = np.array([rows[i]["txt_y"] == rows[i]["im_y"] for i in te])
    masks = {
        "agree": agree,
        "disagree": ~agree,
        "annotator_agree": annotated_agree,
        "annotator_disagree": ~annotated_agree,
    }
    ww = w.flatten().numpy()
    groups = np.array([rows[i]["group"] for i in te])
    gp, tp, ip = (ps[k] for k in ("gate", "text", "image"))
    flips = gp != tp
    edges = np.linspace(0, 1, 21)
    hist = {}
    for k, mask in {"all": np.ones(len(y), dtype=bool), **masks}.items():
        vals = ww[mask]
        hist[k] = {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "hist": np.histogram(vals, bins=edges)[0].tolist(),
            "quantiles": np.quantile(vals, [0.1, 0.9]).tolist(),
        }
    examples = []
    for ix in np.argsort(-np.abs(ww - 0.5)):
        if flips[ix]:
            r = rows[te[ix]]
            examples.append(
                {
                    "id": r["id"],
                    "y": labels[y[ix]],
                    "text_pred": labels[tp[ix]],
                    "image_pred": labels[ip[ix]],
                    "gate_pred": labels[gp[ix]],
                    "text_weight": float(ww[ix]),
                }
            )
    out = {
        "models": {
            k: {**metrics(y, p, per_class=True), **{s: metrics(y[m], p[m]) for s, m in masks.items()}}
            for k, p in ps.items()
        },
        "gate_confusion": confusion_matrix(y, gp, labels=classes).tolist(),
        "gate_weight": hist,
        "gate_ci_vs_text": paired_ci(y, gp, tp, groups),
        "gate_ci_vs_equal": paired_ci(y, gp, ps["late"], groups),
        "gate_ci_vs_matched": paired_ci(y, gp, ps["early_matched"], groups),
        "changes": {
            "n": int(flips.sum()),
            "fixes": int((flips & (gp == y)).sum()),
            "breaks": int((flips & (tp == y)).sum()),
            "gate_chooses_image_when_disagree": int(((~agree) & (gp == ip)).sum()),
        },
        "examples": examples,
    }
    return out


def train(data, results, runs):
    torch.set_num_threads(2)
    seed_all(seed)
    rows, (caption, image, tweet, y) = load_cache(data)
    xs = caption, image, tweet
    tr, va, te = [
        torch.tensor([i for i, r in enumerate(rows) if r["split"] == k]) for k in ("train", "val", "test")
    ]
    gate = Fusion()
    gate.text, tc = fit_probe(tweet, y, tr, va)
    gate.image, ic = fit_probe(image * clip_scale, y, tr, va)
    gate.text_temp.fill_(tc["temperature"])
    gate.image_temp.fill_(ic["temperature"])
    gate.text.requires_grad_(False)
    gate.image.requires_grad_(False)
    with torch.no_grad():
        tt = gate.text(tweet[va]) / gate.text_temp
        ii = gate.image(image[va] * clip_scale) / gate.image_temp
        alpha = max(np.linspace(0, 1, 21), key=lambda a: score(y[va], (a * tt + (1 - a) * ii).argmax(-1)))
    early, matched = Early(), Early(with_tweet=True)
    ec = fit_mlp(early, early.parameters(), xs, y, tr, va)
    mc = fit_mlp(matched, matched.parameters(), xs, y, tr, va)
    gc = fit_mlp(gate, gate.gate.parameters(), xs, y, tr, va, gated=True)
    out = evaluate(gate, early, matched, alpha, rows, [x[te] for x in xs], y[te], te)
    out["fit"] = {
        "text": tc,
        "image": ic,
        "early": ec,
        "early_matched": mc,
        "gate": gc,
        "late_text_weight": float(alpha),
        "seed": seed,
    }
    out["data"] = load(data / "stats.json")
    out["gate_parameters"] = sum(p.numel() for p in gate.parameters())
    out["gate_trainable"] = sum(p.numel() for p in gate.gate.parameters())
    runs.mkdir(parents=True, exist_ok=True)
    torch.save(gate.state_dict(), runs / "gate.pt")
    dump(out, results / "metrics.json")
    for k, m in out["models"].items():
        print(f"{k:15} {m['accuracy']:.3f} {m['macro_f1']:.3f} {m['disagree']['macro_f1']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "runs", "results"):
        ap.add_argument(f"--{k}", type=Path, default=Path(k))
    cfg = ap.parse_args()
    train(cfg.data, cfg.results, cfg.runs)


if __name__ == "__main__":
    main()
