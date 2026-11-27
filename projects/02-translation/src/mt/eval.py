import argparse
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from labcore import dev, dump
from sacrebleu.metrics import BLEU, CHRF
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from mt.data import bos, eos, pad, read
from mt.models import build
from mt.train import marian, scratch_batch

nllb = "facebook/nllb-200-distilled-600M"
kinds = ("gru", "transformer", "marian", "tuned", "nllb")
limits = (10, 20)


def metrics(pred, ref):
    bleu = BLEU()
    chrf = CHRF(word_order=2)
    scores = {
        "bleu": bleu.corpus_score(pred, [ref]).score,
        "chrf": chrf.corpus_score(pred, [ref]).score,
        "ratio": sum(len(s.split()) for s in pred) / sum(len(s.split()) for s in ref),
    }
    return scores, {"bleu": str(bleu.get_signature()), "chrf": str(chrf.get_signature())}


def pieces(tok, ids, scratch=False):
    special = {bos, pad, eos} if scratch else set(tok.all_special_ids)
    keep = [i for i, x in enumerate(ids) if x not in special]
    words = (
        [tok.id_to_piece(ids[i]) for i in keep]
        if scratch
        else tok.convert_ids_to_tokens([ids[i] for i in keep])
    )
    return keep, words


class Runner:
    def __init__(self, kind, data, runs, model=None):
        self.kind = kind
        self.device = dev()
        self.scratch = kind in {"gru", "transformer"}
        if self.scratch:
            self.tok = spm.SentencePieceProcessor(model_file=str(data / "shared.model"))
            ck = torch.load(runs / kind / "best.pt", map_location="cpu")
            self.mdl = build(kind, self.tok.vocab_size(), ck["width"])
            self.mdl.load_state_dict(ck["mdl"])
        else:
            name = model or {"marian": marian, "nllb": nllb, "tuned": runs / "tuned" / "best"}[kind]
            kw = {"src_lang": "eng_Latn", "tgt_lang": "hin_Deva"} if kind == "nllb" else {}
            self.tok = AutoTokenizer.from_pretrained(name, **kw)
            if kind == "nllb" and self.device.type == "cuda":
                kw = {"torch_dtype": torch.float16}
            else:
                kw = {}
            self.mdl = AutoModelForSeq2SeqLM.from_pretrained(name, attn_implementation="eager", **kw)
        self.mdl.to(self.device).eval()

    @torch.inference_mode()
    def translate(self, src, beam=4, align=False):
        if self.scratch:
            x = scratch_batch(self.tok, [(s, "") for s in src])[0].to(self.device)
            enc = self.mdl.encode(x)
            y = x.new_full((len(src), 1), bos)
            done = x.new_zeros(len(src), dtype=torch.bool)
            weights = []
            state = enc[-1]
            for _ in range(min(96, x.size(1) * 2 + 10)):
                if self.kind == "gru":
                    logits, state, a = self.mdl.step(enc, state, y[:, -1])
                else:
                    logits, a = self.mdl.decode(enc, y, attn=align, last_only=True)
                    logits = logits[:, -1]
                    if align:
                        a = a[:, -1]
                logits[:, [pad, bos]] = -torch.inf
                token = logits.argmax(-1).masked_fill(done, eos)
                y = torch.cat((y, token[:, None]), 1)
                if align:
                    weights.append(a[0].cpu().numpy())
                done |= token.eq(eos)
                if done.all():
                    break
            ids = [list(seq[: seq.index(eos)] if eos in seq else seq) for seq in y[:, 1:].tolist()]
            text = self.tok.decode(ids)
            if not align:
                return text
            tgt = ids[0]
            matrix = np.stack(weights)[: len(tgt)]
        else:
            xx = self.tok(src, padding=True, truncation=True, max_length=256, return_tensors="pt").to(
                self.device
            )
            kw = {}
            if self.kind == "nllb":
                kw["forced_bos_token_id"] = self.tok.convert_tokens_to_ids("hin_Deva")
            y = self.mdl.generate(**xx, num_beams=beam, max_new_tokens=128, **kw)
            text = self.tok.batch_decode(y, skip_special_tokens=True)
            if not align:
                return text
            x = xx.input_ids
            tgt = y[0, 1:].tolist()
            out = self.mdl(**xx, decoder_input_ids=y[:, :-1], output_attentions=True, use_cache=False)
            matrix = out.cross_attentions[-1][0].mean(0).cpu().numpy()

        sx, en = pieces(self.tok, x[0].tolist(), self.scratch)
        sy, hi = pieces(self.tok, tgt, self.scratch)
        return {
            "source": src[0],
            "text": text[0],
            "en": en,
            "hi": hi,
            "weights": matrix[np.ix_(sy, sx)].round(5).tolist(),
        }


class Int8Nllb:
    def __init__(self, model, threads, tokenizer=None):
        from ctranslate2 import Translator

        self.device = "cpu"
        self.scratch = False
        self.translator = Translator(
            str(model), device=self.device, compute_type="int8", intra_threads=threads
        )
        self.tok = AutoTokenizer.from_pretrained(
            nllb, use_fast=False, src_lang="eng_Latn", tgt_lang="hin_Deva"
        )

    def translate(self, src, beam=4):
        batch = self.tok(src, truncation=True, max_length=256)["input_ids"]
        tokens = [self.tok.convert_ids_to_tokens(s) for s in batch]
        result = self.translator.translate_batch(
            tokens,
            target_prefix=[["hin_Deva"] for _ in src],
            beam_size=beam,
            max_decoding_length=128,
        )
        ids = [self.tok.convert_tokens_to_ids(r.hypotheses[0]) for r in result]
        return self.tok.batch_decode(ids, skip_special_tokens=True)


def take(rows, n, seed=42):
    if not n or n >= len(rows):
        return rows
    idx = sorted(np.random.default_rng(seed).choice(len(rows), n, replace=False))
    return [rows[i] for i in idx]


def assess(runner, rows, batch, beam):
    src, ref = map(list, zip(*rows, strict=True))
    runner.translate(src[: min(batch, len(src))], beam)
    t = time.perf_counter()
    pred = []
    for i in range(0, len(src), batch):
        pred.extend(runner.translate(src[i : i + batch], beam))
    ms = (time.perf_counter() - t) * 1000 / len(src)
    scores, signs = metrics(pred, ref)
    lens = np.array([len(x.split()) for x in src])
    masks = (lens <= limits[0], (lens > limits[0]) & (lens <= limits[1]), lens > limits[1])
    by_len = []
    for key, mask in zip(("1–10", "11–20", "21+"), masks, strict=True):
        idx = np.flatnonzero(mask)
        if len(idx):
            b, _ = metrics([pred[i] for i in idx], [ref[i] for i in idx])
            by_len.append({"words": key, "n": len(idx), "bleu": b["bleu"]})
    return {
        "n": len(rows),
        "batch": batch,
        "beam": beam,
        "ms": ms,
        **scores,
        "signature": signs,
        "by_length": by_len,
    }, [{"en": en, "ref": hi, "pred": p} for en, hi, p in zip(src, ref, pred, strict=True)]


def evaluate(args):
    torch.set_num_threads(args.threads)
    if args.ct2 and args.kind != "nllb":
        raise ValueError("--ct2 is available for the NLLB reference")
    runner = (
        Int8Nllb(args.ct2, args.threads, args.model)
        if args.ct2
        else Runner(args.kind, args.data, args.runs, args.model)
    )
    sets = {}
    for name in ("test", "flores"):
        rows = take(read(args.data / f"{name}.jsonl"), args.limit)
        beam = 1 if runner.scratch else args.beam
        sets[name], pred = assess(runner, rows, args.batch, beam)
        dump(pred, args.runs / "predictions" / f"{args.kind}-{name}.json")
        print(args.kind, name, sets[name], flush=True)
    result = {"kind": args.kind, "device": str(runner.device), "sets": sets}
    if args.ct2:
        result["runtime"] = "CTranslate2 int8"
    if args.kind in {"gru", "transformer", "tuned"}:
        samples = read(Path(__file__).resolve().parents[2] / "scripts" / "samples.jsonl")
        result["examples"] = [runner.translate([s], beam=1, align=True) for s, _ in samples]
    if args.sweep and args.kind == "tuned":
        val = take(read(args.data / "validation.jsonl"), args.sweep)
        result["sweep"] = [assess(runner, val, args.batch, beam)[0] for beam in (1, 2, 4, 8)]
    dump(result, args.out / f"{args.kind}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=kinds)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sweep", type=int, default=0)
    ap.add_argument("--model", help="use a local copy of a pretrained checkpoint")
    ap.add_argument("--ct2", type=Path, help="local CTranslate2 int8 NLLB model directory")
    evaluate(ap.parse_args())


if __name__ == "__main__":
    main()
