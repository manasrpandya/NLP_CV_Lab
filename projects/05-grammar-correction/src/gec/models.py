import torch
from transformers import AutoModelForSeq2SeqLM, AutoModelForTokenClassification, AutoTokenizer

detector = "google/electra-small-discriminator"
pretrained = "Unbabel/gec-t5_small"
revision = {
    detector: "fa8239aadc095e9164941d05878b98afe9b953c3",
    pretrained: "c958d53bfbce19c87342b69fc6bcaba7303d076f",
}
prefix = "gec: "
length = 128


def load_model(name, task, device):
    opts = {"revision": revision[name]} if name in revision else {}
    tok = AutoTokenizer.from_pretrained(name, **opts)
    if task == "detect":
        mdl = AutoModelForTokenClassification.from_pretrained(
            name, id2label={0: "ok", 1: "error"}, label2id={"ok": 0, "error": 1}, **opts
        )
    else:
        mdl = AutoModelForSeq2SeqLM.from_pretrained(name, **opts)
    return tok, mdl.to(device)


def word_starts(ids):
    prev = None
    for i, word in enumerate(ids):
        if word is not None and word != prev:
            yield i, word
        prev = word


def detect_batch(tok, batch):
    enc = tok(
        [r.words for r in batch],
        is_split_into_words=True,
        truncation=True,
        max_length=length,
        padding=True,
        return_tensors="pt",
    )
    labels = torch.full_like(enc.input_ids, -100)
    for i, r in enumerate(batch):
        tags = r.labels()
        for j, word in word_starts(enc.word_ids(i)):
            labels[i, j] = tags[word]
    enc["labels"] = labels
    return enc


def correct_batch(tok, batch):
    enc = tok(
        [prefix + r.source for r in batch],
        truncation=True,
        max_length=length,
        padding=True,
        return_tensors="pt",
    )
    targets = tok(
        text_target=[r.target() for r in batch],
        truncation=True,
        max_length=length,
        padding=True,
        return_tensors="pt",
    )
    enc["labels"] = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
    return enc


@torch.inference_mode()
def scores(tok, mdl, batch):
    enc = detect_batch(tok, batch)
    mask = enc.pop("labels") != -100
    probs = mdl(**enc.to(mdl.device)).logits.float().softmax(dim=-1)[:, :, 1].cpu()
    return [row[keep].tolist() for row, keep in zip(probs, mask, strict=True)]


@torch.inference_mode()
def generate(tok, mdl, texts, beams=1):
    enc = tok(
        [prefix + text for text in texts],
        padding=True,
        truncation=True,
        max_length=length,
        return_tensors="pt",
    ).to(mdl.device)
    ids = mdl.generate(**enc, num_beams=beams, max_length=length, do_sample=False, use_cache=True)
    return [
        s.strip() or text
        for s, text in zip(tok.batch_decode(ids, skip_special_tokens=True), texts, strict=True)
    ]
