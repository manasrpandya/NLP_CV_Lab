import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

numbers = dict(
    zip("none zero one two three four five six seven eight nine ten".split(), ["0", *map(str, range(11))])
)
articles = {"a", "an", "the"}
punct = '; / [ ] " { } ( ) = + \\ _ - > < @ ` , ? !'.split()
comma = re.compile(r"\d,\d")
period = re.compile(r"\.(?!\d)")
contractions = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldve": "could've",
    "couldnt": "couldn't",
    "couldntve": "couldn't've",
    "couldn'tve": "couldn't've",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hadntve": "hadn't've",
    "hadn'tve": "hadn't've",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hed've": "he'd've",
    "he'dve": "he'd've",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "isnt": "isn't",
    "itd": "it'd",
    "itd've": "it'd've",
    "it'dve": "it'd've",
    "itll": "it'll",
    "let's": "let's",
    "maam": "ma'am",
    "mightnt": "mightn't",
    "mightntve": "mightn't've",
    "mightn'tve": "mightn't've",
    "mightve": "might've",
    "mustnt": "mustn't",
    "mustve": "must've",
    "neednt": "needn't",
    "notve": "not've",
    "oclock": "o'clock",
    "oughtnt": "oughtn't",
    "ow's'at": "'ow's'at",
    "'ows'at": "'ow's'at",
    "'ow'sat": "'ow's'at",
    "shant": "shan't",
    "shed've": "she'd've",
    "she'dve": "she'd've",
    "she's": "she's",
    "shouldve": "should've",
    "shouldnt": "shouldn't",
    "shouldntve": "shouldn't've",
    "shouldn'tve": "shouldn't've",
    "somebody'd": "somebodyd",
    "somebodyd've": "somebody'd've",
    "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll",
    "somebodys": "somebody's",
    "someoned": "someone'd",
    "someoned've": "someone'd've",
    "someone'dve": "someone'd've",
    "someonell": "someone'll",
    "someones": "someone's",
    "somethingd": "something'd",
    "somethingd've": "something'd've",
    "something'dve": "something'd've",
    "somethingll": "something'll",
    "thats": "that's",
    "thered": "there'd",
    "thered've": "there'd've",
    "there'dve": "there'd've",
    "therere": "there're",
    "theres": "there's",
    "theyd": "they'd",
    "theyd've": "they'd've",
    "they'dve": "they'd've",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "twas": "'twas",
    "wasnt": "wasn't",
    "wed've": "we'd've",
    "we'dve": "we'd've",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whens": "when's",
    "whered": "where'd",
    "wheres": "where's",
    "whereve": "where've",
    "whod": "who'd",
    "whod've": "who'd've",
    "who'dve": "who'd've",
    "wholl": "who'll",
    "whos": "who's",
    "whove": "who've",
    "whyll": "why'll",
    "whyre": "why're",
    "whys": "why's",
    "wont": "won't",
    "wouldve": "would've",
    "wouldnt": "wouldn't",
    "wouldntve": "wouldn't've",
    "wouldn'tve": "wouldn't've",
    "yall": "y'all",
    "yall'll": "y'all'll",
    "y'allll": "y'all'll",
    "yall'd've": "y'all'd've",
    "y'alld've": "y'all'd've",
    "y'all'dve": "y'all'd've",
    "youd": "you'd",
    "youd've": "you'd've",
    "you'dve": "you'd've",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}


def clean(s):
    return s.replace("\n", " ").replace("\t", " ").strip()


@lru_cache(maxsize=8192)
def normalize(s):
    raw = clean(s)
    s = raw
    numeric_comma = comma.search(raw)
    for p in punct:
        remove = numeric_comma or p + " " in raw or " " + p in raw
        s = s.replace(p, "" if remove else " ")
    words = (numbers.get(w, w) for w in period.sub("", s).lower().split())
    return " ".join(contractions.get(w, w) for w in words if w not in articles)


def credit(matches, total=10):
    return (
        (matches * min(1, (matches - 1) / 3) + (total - matches) * min(1, matches / 3)) / total
        if matches
        else 0.0
    )


def vqa_score(pred, answers):
    refs = [clean(x) for x in answers]
    pred = clean(pred)
    if len(set(refs)) > 1:
        refs = [normalize(x) for x in refs]
        pred = normalize(pred)
    return credit(refs.count(pred), len(refs))


def summarize(rows, preds):
    groups = defaultdict(list)
    for r, pred in zip(rows, preds, strict=True):
        score = vqa_score(pred, r["answers"])
        groups["overall"].append(score)
        groups[r["type"]].append(score)
    return {key: {"n": len(vals), "acc": float(np.mean(vals))} for key, vals in groups.items()}


def consistency(rows, preds):
    groups = defaultdict(list)
    for r, pred in zip(rows, preds, strict=True):
        groups[r["group"]].append((r["variant"], normalize(pred), vqa_score(pred, r["answers"])))
    agreement, all_agree, all_correct, orig, variants = [], [], [], [], []
    for group in groups.values():
        group.sort()
        choices = [x[1] for x in group]
        scores = [x[2] for x in group]
        agreement.extend(x == choices[0] for x in choices[1:])
        all_agree.append(len(set(choices)) == 1)
        all_correct.append(min(scores) >= 0.6)
        orig.append(scores[0])
        variants.extend(scores[1:])
    return {
        "n_groups": len(groups),
        "pair_agreement": float(np.mean(agreement)),
        "all_agree": float(np.mean(all_agree)),
        "all_correct": float(np.mean(all_correct)),
        "original_acc": float(np.mean(orig)),
        "variant_acc": float(np.mean(variants)),
    }


def prefixes(question):
    words = re.findall(r"[\w'-]+", question.lower())
    return [" ".join(words[:n]) for n in range(min(4, len(words)), -1, -1)]


class Prior:
    def __init__(self, rows, min_support=15):
        counts = defaultdict(Counter)
        seen = Counter()
        for row in rows:
            answers = [normalize(a) for a in row["answers"]]
            for prefix in prefixes(row["question"]):
                counts[prefix].update(answers)
                seen[prefix] += 1
        self.answers = {
            p: c.most_common(1)[0][0] for p, c in counts.items() if not p or seen[p] >= min_support
        }

    def __call__(self, question):
        return next(self.answers[p] for p in prefixes(question) if p in self.answers)
