import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
from huggingface_hub import hf_hub_download

iitb = "cfilt/iitb-english-hindi"
flores = "DGME/FLORES-200"
iitb_rev = "321516f50bdcc1214fa75164c545478976ed84bd"
flores_rev = "8a8758a392e429432f6e95fcac1445550a4d3ccd"
pad, bos, eos, unk = range(4)
space = re.compile(r"\s+")
english = re.compile(r"[a-zA-Z]")
hindi = re.compile(r"[\u0900-\u097f]")


def norm(s):
    return space.sub(" ", unicodedata.normalize("NFC", s)).strip()


def clean(en, hi):
    en, hi = norm(en), norm(hi)
    a, b = len(en.split()), len(hi.split())
    if 2 <= min(a, b) <= max(a, b) <= 48 and max(a, b) <= 3 * min(a, b):
        if english.search(en) and hindi.search(hi) and max(len(en), len(hi)) <= 450:
            return en, hi
    return None


def read(p):
    with Path(p).open() as f:
        return [tuple(json.loads(line)) for line in f]


def write(p, rows):
    with p.open("w") as f:
        for pair in rows:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")


def split(root, name):
    p = root / "raw" / f"{name}.parquet"
    if not p.exists():
        p = hf_hub_download(
            iitb, f"data/{name}-00000-of-00001.parquet", repo_type="dataset", revision=iitb_rev
        )
    return pq.read_table(p, columns=["translation"]).column("translation").combine_chunks()


def prepare(root, n, vocab, seed):
    root.mkdir(parents=True, exist_ok=True)
    held = set()
    for name in ("validation", "test"):
        rows = [(x["en"], x["hi"]) for x in split(root, name).to_pylist()]
        write(root / f"{name}.jsonl", rows)
        held.update(norm(en).casefold() for en, _ in rows)

    paths = []
    for lang in ("eng_Latn", "hin_Deva"):
        p = root / "raw" / f"{lang}.devtest"
        paths.append(
            p
            if p.exists()
            else hf_hub_download(flores, f"devtest/{lang}.devtest", repo_type="dataset", revision=flores_rev)
        )
    lines = [Path(p).read_text(encoding="utf-8").splitlines() for p in paths]
    rows = list(zip(*lines, strict=True))
    write(root / "flores.jsonl", rows)
    held.update(norm(en).casefold() for en, _ in rows)

    train = split(root, "train")
    rows = []
    seen = set()
    for i in np.random.default_rng(seed).permutation(len(train)):
        x = train[int(i)].as_py()
        pair = clean(x["en"], x["hi"])
        if pair is None or pair in seen or pair[0].casefold() in held:
            continue
        rows.append(pair)
        seen.add(pair)
        if len(rows) == n:
            break
    write(root / "train.jsonl", rows)
    spm.SentencePieceTrainer.train(
        sentence_iterator=(s for pair in rows for s in pair),
        model_prefix=str(root / "shared"),
        vocab_size=vocab,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=pad,
        bos_id=bos,
        eos_id=eos,
        unk_id=unk,
        shuffle_input_sentence=False,
        num_threads=2,
        minloglevel=2,
    )
    print(f"{len(rows):,} training pairs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--n", type=int, default=60_000)
    ap.add_argument("--vocab", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    prepare(args.data, args.n, args.vocab, args.seed)


if __name__ == "__main__":
    main()
