import hashlib
import json
import random
from pathlib import Path

root = Path("data")
squad_id = "rajpurkar/squad_v2"
mrqa_id = "mrqa-workshop/mrqa"
ood_sets = ["NewsQA", "NaturalQuestionsShort", "TriviaQA-web"]


def ex(i, title, ctx, q, golds, starts):
    return {"id": i, "title": title, "context": ctx, "question": q, "answers": golds, "starts": starts}


def load_squad(split):
    # list of dicts, answers == [] for the unanswerable questions
    from datasets import load_dataset

    ds = load_dataset(squad_id, cache_dir=str(root / "hf"))[split]
    return [
        ex(
            r["id"],
            r["title"],
            r["context"],
            r["question"],
            r["answers"]["text"],
            r["answers"]["answer_start"],
        )
        for r in ds
    ]


def half(title):
    # dev is split by article so tuning and reporting never see the same text. md5 so it is stable
    return int(hashlib.md5(title.encode()).hexdigest(), 16) % 2


def halves(dev):
    return [e for e in dev if half(e["title"]) == 0], [e for e in dev if half(e["title"]) == 1]


def load_mrqa(sub, n=1500, seed=0):
    # random dev sample of one mrqa sub-dataset, cached as json. all questions are answerable.
    # streamed so only the validation file is read, the full mrqa train split is several gb
    p = root / "mrqa" / f"{sub}.json"
    if p.exists():
        return json.loads(p.read_text())
    from datasets import load_dataset

    ds = load_dataset(mrqa_id, split="validation", streaming=True)
    rows = [r for r in ds if r["subset"] == sub]
    idx = random.Random(seed).sample(range(len(rows)), min(n, len(rows)))
    out = []
    for i in sorted(idx):
        r = rows[i]
        out.append(ex(r["qid"], sub, r["context"], r["question"], sorted(set(r["answers"])), []))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out))
    return out


def articles(dev):
    # regroup dev by article: one long text per title (paragraphs in order, blank line between), plus the
    # char offset of every paragraph so gold answers can be located in the article
    arts = {}
    for e in dev:
        a = arts.setdefault(e["title"], {"paras": [], "qs": []})
        if e["context"] not in a["paras"]:
            a["paras"].append(e["context"])
        a["qs"].append(e)
    out = {}
    for t, a in arts.items():
        off, pos = [], 0
        for p in a["paras"]:
            off.append(pos)
            pos += len(p) + 2
        out[t] = {"text": "\n\n".join(a["paras"]), "paras": a["paras"], "off": off, "qs": a["qs"]}
    return out


def doc_questions(dev, n=600, seed=0):
    # n questions from the dev set, half answerable, each with the article it came from and gold spans
    # located inside the article text (char ranges)
    arts = articles(dev)
    r = random.Random(seed)
    qs = [e for e in dev]
    r.shuffle(qs)
    has = [e for e in qs if e["answers"]][: n // 2]
    no = [e for e in qs if not e["answers"]][: n - n // 2]
    out = []
    for e in sorted(has + no, key=lambda e: e["id"]):
        a = arts[e["title"]]
        o = a["off"][a["paras"].index(e["context"])]
        spans = [(o + s, o + s + len(t)) for t, s in zip(e["answers"], e["starts"])]
        out.append({**e, "article": e["title"], "spans": spans})
    return out, arts
