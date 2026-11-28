import argparse
import json
import re
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import sentencepiece as spm
from huggingface_hub import hf_hub_download
from sacrebleu.metrics import CHRF

from .metrics import area, intersection
from .ocr import Region, reading_order, rectangle, session

revs = {
    "en": ("en-hi", "7aad72006a1588a9c3485ed6203aed99eebbc872"),
    "hi": ("hi-en", "99853100ed9d932987a6816e8cf7b1b6742a6116"),
}


def translation_input(text, lang):
    if lang == "en":
        return re.sub(r"\b[A-Z]{4,}\b", lambda m: m[0].lower(), text, flags=re.ASCII)
    return text


class Opus:
    def __init__(self, lang):
        self.lang = lang
        direction, rev = revs[lang]

        def path(name):
            return hf_hub_download(f"Xenova/opus-mt-{direction}", name, revision=rev)

        self.vocab = json.loads(Path(path("vocab.json")).read_text())
        self.inverse = {v: k for k, v in self.vocab.items()}
        self.source = spm.SentencePieceProcessor(model_file=path("source.spm"))
        self.target = spm.SentencePieceProcessor(model_file=path("target.spm"))
        cfg = json.loads(Path(path("config.json")).read_text())
        self.start = cfg["decoder_start_token_id"]
        self.eos = cfg["eos_token_id"]
        self.encoder = session(path("onnx/encoder_model_quantized.onnx"))
        self.decoder = session(path("onnx/decoder_model_quantized.onnx"))

    def __call__(self, text, *, normalise=True):
        if not text:
            return ""
        if normalise:
            text = translation_input(text, self.lang)
        tokens = self.source.encode(text, out_type=str)[:127]
        ids = [[self.vocab.get(piece, self.vocab["<unk>"]) for piece in tokens] + [self.eos]]
        x = np.array(ids, dtype=np.int64)
        mask = np.ones_like(x)
        hidden = self.encoder.run(["last_hidden_state"], {"input_ids": x, "attention_mask": mask})[0]
        out = [self.start]
        for _ in range(63):
            logits = self.decoder.run(
                ["logits"],
                {
                    "encoder_attention_mask": mask,
                    "encoder_hidden_states": hidden,
                    "input_ids": np.array([out], dtype=np.int64),
                },
            )[0]
            nxt = int(logits[0, -1].argmax())
            if nxt == self.eos:
                break
            out.append(nxt)
        return self.target.decode([self.inverse[k] for k in out[1:] if k != self.start]).strip()


def extract(row, box):
    region = rectangle(*box)
    hits = []
    for p in row["pred"]:
        q = np.array(p["quad"], np.float32)
        if p["text"] and intersection(region, q) > 0.5 * area(q):
            hits.append(Region(q, p["text"]))
    return " ".join(r.text for line in reading_order(hits) for r in line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=("en", "hi"), nargs="+", default=["en", "hi"])
    args = parser.parse_args()
    root = Path("results")
    refs = json.loads((root / "sign-texts.json").read_text())
    chrf = CHRF()
    res = {"signature": ""}
    for lang in args.lang:
        mt = Opus(lang)
        mt("Exit" if lang == "en" else "निकास")
        examples = [dict(row) for row in refs[lang]]
        predictions = json.loads((root / f"predictions-{lang}.json").read_text())
        cases = [
            ("transcript", [row["source"] for row in examples]),
            *(
                (name, [extract(by_image[row["image"]], row["box"]) for row in examples])
                for name, rows in predictions.items()
                for by_image in [{row["image"]: row for row in rows}]
            ),
        ]
        if lang == "en":
            cases.append(("paddle_raw", dict(cases)["paddle"]))
        scores = {}
        for name, inputs in cases:
            times, out = [], []
            for row, text in zip(examples, inputs, strict=True):
                start = perf_counter()
                model_input = text if name == "paddle_raw" else translation_input(text, lang)
                hyp = mt(model_input, normalise=False)
                if text:
                    times.append((perf_counter() - start) * 1000)
                row[name] = {"input": text, "model_input": model_input, "output": hyp}
                out.append(hyp)
            score = chrf.corpus_score(out, [[row["reference"] for row in examples]]).score
            scores[name] = {"chrf": score, "ms": median(times) if times else None, "nonempty": len(times)}
        res[lang] = {"scores": scores, "examples": examples}
        print(lang, scores, flush=True)
    res["signature"] = str(chrf.get_signature())
    (root / "translation.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
