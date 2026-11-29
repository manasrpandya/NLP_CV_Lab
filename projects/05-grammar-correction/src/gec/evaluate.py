import argparse
import tempfile
from pathlib import Path

import errant
import spacy
from labcore import dump, load
from tqdm import tqdm

from gec.baseline import Rules
from gec.data import Row, files, jfleg, rows, train_val
from gec.metrics import annotate, corpus_gleu, correction, token_metrics

limits = [round(i / 100, 3) for i in range(5, 100, 5)]


def evaluation_data(seed):
    tr, bea = files()
    _, val = train_val(tr, seed=seed)
    _, src, _ = jfleg()
    nlp = spacy.blank("en")
    jfl = [
        Row([word.text for word in doc if not word.is_space], {})
        for doc in nlp.pipe(src.read_text(encoding="utf-8").splitlines())
    ]
    return {"val": val, "bea": rows(bea), "jfleg": jfl}


def save_checkpoint(data, path):
    stage = path.with_suffix(".tmp")
    dump(data, stage)
    stage.replace(path)


def infer(method, splits, args):
    path = Path(args.cache) / f"{method}.json"
    if method in {"pretrained", "rules"}:
        splits = {k: v for k, v in splits.items() if k != "val"}
    out = load(path) if path.exists() and not args.refresh else {}
    if all(k in out for k in splits):
        return out
    if method == "rules":
        rule = Rules()
        out = {k: [rule(r.source) for r in v] for k, v in splits.items()}
    else:
        import torch

        from gec.models import generate, load_model, pretrained, scores

        torch.set_num_threads(2)
        task = "detect" if method == "detector" else "correct"
        name = {"detector": args.detector, "pretrained": pretrained, "tuned": args.corrector}[method]
        tok, mdl = load_model(name, task, args.device)
        mdl.eval()
        for key, data in splits.items():
            if key in out:
                continue
            partial = path.with_name(f".{path.stem}-{key}.json")
            # length sorting avoids padding every batch to its longest outlier
            order = sorted(range(len(data)), key=lambda i: len(data[i].words))
            preds = load(partial) if partial.exists() and not args.refresh else [None] * len(data)
            order = [i for i in order if preds[i] is None]
            starts = tqdm(range(0, len(order), args.bs), desc=f"{method} / {key}")
            for start in starts:
                ids = order[start : start + args.bs]
                batch = [data[i] for i in ids]
                res = (
                    scores(tok, mdl, batch)
                    if task == "detect"
                    else generate(tok, mdl, [r.source for r in batch], args.beams)
                )
                for i, x in zip(ids, res, strict=True):
                    preds[i] = x
                if start % (args.bs * 8) == 0:
                    save_checkpoint(preds, partial)
            out[key] = preds
            save_checkpoint(out, path)
            partial.unlink(missing_ok=True)
    save_checkpoint(out, path)
    return out


def gate(scores, threshold):
    return [max(row, default=0) >= threshold for row in scores]


def fit_thresholds(val, pred, probs, hyp):
    token_sweep = [{"threshold": t, **token_metrics(val, probs, t)} for t in limits]
    token = max(token_sweep, key=lambda r: (r["f05"], r["p"]))
    base = correction(val, pred, hyp)
    sweep = [{"threshold": t, **correction(val, pred, hyp, gate(probs, t))} for t in limits]
    viable = [r for r in sweep if r["p"] >= base["p"] + 0.01 and r["r"] >= 0.8 * base["r"]]
    chosen = max(viable or sweep, key=lambda r: (r["f05"], r["p"]))
    return token["threshold"], chosen["threshold"], token_sweep, sweep


def normalized(nlp, seq):
    return [" ".join(t.text for t in doc if not t.is_space) for doc in nlp.pipe(seq)]


def score(splits, args):
    raw = {k: load(Path(args.cache) / f"{k}.json") for k in ("detector", "rules", "pretrained", "tuned")}
    probs = raw.pop("detector")
    ann = errant.load("en")
    val, bea, jfl = (splits[k] for k in ("val", "bea", "jfleg"))
    val_pred = raw["tuned"]["val"]
    th, gate_th, token_sweep, gate_sweep = fit_thresholds(
        val, val_pred, probs["val"], annotate(ann, val, val_pred)
    )
    raw["copy"] = {k: [r.source for r in v] for k, v in splits.items()}
    result = {
        "data": {k: len(v) for k, v in splits.items()},
        "beams": args.beams,
        "detector": {
            "threshold": th,
            "validation": token_metrics(val, probs["val"], th),
            "bea": token_metrics(bea, probs["bea"], th),
            "bea_at_05": token_metrics(bea, probs["bea"], 0.5),
            "sweep": token_sweep,
        },
        "gate": {
            "threshold": gate_th,
            "sweep": [{k: v for k, v in r.items() if k != "types"} for r in gate_sweep],
        },
        "methods": {},
    }

    scorer, src, refs = jfleg()
    with tempfile.TemporaryDirectory() as tmp:
        clean_src, *clean_refs = [Path(tmp) / p.name for p in (src, *refs)]
        nlp = spacy.blank("en")
        for a, b in zip((src, *refs), (clean_src, *clean_refs), strict=True):
            b.write_text(
                "\n".join(normalized(nlp, a.read_text(encoding="utf-8").splitlines())) + "\n",
                encoding="utf-8",
            )
        for method in ("copy", "rules", "pretrained", "tuned", "gated"):
            preds = raw["tuned" if method == "gated" else method]
            mask = gate(probs["bea"], gate_th) if method == "gated" else None
            if method != "gated":
                hyp = annotate(ann, bea, preds["bea"])
            res = correction(bea, preds["bea"], hyp, mask)
            j_pred = preds["jfleg"]
            if method == "gated":
                j_pred = [
                    p if flag else r.source
                    for r, p, flag in zip(jfl, j_pred, gate(probs["jfleg"], gate_th), strict=True)
                ]
            res["gleu"] = corpus_gleu(scorer, clean_src, clean_refs, normalized(nlp, j_pred), tmp)
            result["methods"][method] = res
            print(method, {k: res[k] for k in ("p", "r", "f05", "overcorrection", "gleu")}, flush=True)
    dump(result, args.out)
    print("detector", result["detector"]["bea"], "gate cutoff", gate_th, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["detector", "rules", "pretrained", "tuned", "score"])
    ap.add_argument("--detector", default="runs/detect")
    ap.add_argument("--corrector", default="runs/correct")
    ap.add_argument("--cache", default="runs/pred")
    ap.add_argument("--out", default="results/metrics.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    splits = evaluation_data(args.seed)
    if args.method == "score":
        score(splits, args)
    else:
        infer(args.method, splits, args)


if __name__ == "__main__":
    main()
