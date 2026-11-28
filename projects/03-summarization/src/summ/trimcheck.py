# is the onnx fp32 gap caused by the vocabulary trim or by the export and decoding loop?
import numpy as np
import torch
from labcore import dump, load
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from summ import data
from summ.export import Ort


def main():
    ds, sc, _ = data.load("cnndm", "test")
    xs = [data.with_prefix(ds[int(i)][sc], "medium") for i in data.subset(len(ds), 2000)[:40]]
    tok = AutoTokenizer.from_pretrained("runs/trimmed")
    mdl = AutoModelForSeq2SeqLM.from_pretrained("runs/trimmed").eval()
    full_tok = AutoTokenizer.from_pretrained("manasrpandya/cnndm-summ")
    full = AutoModelForSeq2SeqLM.from_pretrained("manasrpandya/cnndm-summ").eval()
    o = Ort("runs/onnx/onnx", q=False)
    kw = dict(num_beams=1, do_sample=False, max_length=142, no_repeat_ngram_size=3)
    a, b = [], []
    for x in xs:
        e = tok(x, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            t = tok.decode(mdl.generate(**e, **kw)[0], skip_special_tokens=True).strip()
            f = full_tok.decode(
                full.generate(**full_tok(x, truncation=True, max_length=512, return_tensors="pt"), **kw)[0],
                skip_special_tokens=True,
            ).strip()
        n = o.gen(e["input_ids"].numpy().astype(np.int64), e["attention_mask"].numpy().astype(np.int64))
        n = tok.decode(n, skip_special_tokens=True).strip()
        a.append(t == n)
        b.append(t == f)
    o = load("results/onnx.json")
    o["trim_check"] = {
        "n": len(xs),
        "onnx_fp32_same_as_trimmed_torch": float(np.mean(a)),
        "trimmed_torch_same_as_full_torch": float(np.mean(b)),
    }
    dump(o, "results/onnx.json")
    print(o["trim_check"])


if __name__ == "__main__":
    main()
