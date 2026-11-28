import argparse
import time
from pathlib import Path

import numpy as np
import torch
from labcore import dump, load

from qa import data, reader

# key -> (hub id or local path, label for tables, params in millions)
readers = {
    "distilbert": ("distilbert/distilbert-base-cased-distilled-squad", "DistilBERT (SQuAD 1.1)", 65),
    "tinyroberta": ("deepset/tinyroberta-squad2", "TinyRoBERTa", 82),
    "roberta-base": ("deepset/roberta-base-squad2", "RoBERTa-base", 124),
    "deberta-base": ("deepset/deberta-v3-base-squad2", "DeBERTa-v3-base", 184),
    "roberta-large": ("deepset/roberta-large-squad2", "RoBERTa-large", 355),
    "student": ("ckpt/student", "MiniLMv2-L12 + KD (ours)", 40),
    "student-hard": ("ckpt/student-hard", "MiniLMv2-L12, hard labels", 40),
}
pred_dir = Path("runs/pred")


def sets():
    dev = data.load_squad("validation")
    out = {"dev": dev}
    for s in data.ood_sets:
        out[s] = data.load_mrqa(s)
    return out


def run_one(key, which=None, bs=32):
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    p, _, _ = readers[key]
    ss = sets()
    todo = [s for s in (which or ss) if not (pred_dir / key / f"{s}.json").exists()]
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(p)
    mdl = AutoModelForQuestionAnswering.from_pretrained(p).cuda().eval()
    for s in todo:
        t0 = time.time()
        r = reader.predict(mdl, tok, ss[s], bs=bs)
        assert all(np.isfinite(x["score"]) for x in r), f"non-finite scores {key} {s}"
        dump(
            {"sec": time.time() - t0, "pred": [{"id": e["id"], **x} for e, x in zip(ss[s], r)]},
            pred_dir / key / f"{s}.json",
        )
        print(key, s, f"{time.time() - t0:.0f}s", flush=True)
    del mdl
    torch.cuda.empty_cache()


def get(key, s):
    return load(pred_dir / key / f"{s}.json")["pred"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*", default=list(readers))
    ap.add_argument("--sets", nargs="*")
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    for k in a.keys:
        run_one(k, a.sets, a.bs)


if __name__ == "__main__":
    main()
