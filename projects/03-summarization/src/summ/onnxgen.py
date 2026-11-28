import argparse
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from summ import data
from summ.export import Ort


def main():
    # the int8 onnx model with the trimmed tokenizer and greedy decoding, which is what the demo page runs
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="runs/onnx/onnx")
    ap.add_argument("--tok", default="runs/trimmed")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="runs/ours-int8")
    a = ap.parse_args()

    ds, sc, tc = data.load("cnndm", "test")
    sub = ds.select([int(i) for i in data.subset(len(ds), a.n)])
    tok = AutoTokenizer.from_pretrained(a.tok)
    o = Ort(a.onnx, q=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "gens.jsonl"
    done = len(p.read_text().splitlines()) if p.exists() else 0
    t0 = time.time()
    with open(p, "a") as f:
        for i in tqdm(range(done, len(sub)), mininterval=60):
            r = sub[i]
            e = tok(data.with_prefix(r[sc], "medium"), truncation=True, max_length=512, return_tensors="np")
            ids = o.gen(e["input_ids"].astype(np.int64), e["attention_mask"].astype(np.int64))
            hyp = tok.decode(ids, skip_special_tokens=True).strip()
            f.write(json.dumps({"id": r["id"], "hyp": hyp, "ref": r[tc]}) + "\n")
            f.flush()
    json.dump(
        {"args": vars(a), "sec": time.time() - t0, "n": len(sub)}, open(out / "gen.json", "w"), indent=2
    )
    print("done")


if __name__ == "__main__":
    main()
