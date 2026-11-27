import re

import numpy as np


def diversity(caps):
    words = [re.findall(r"[a-z0-9']+", s.lower()) for s in caps]
    vocab = {w for seq in words for w in seq}
    pairs = [p for seq in words for p in zip(seq, seq[1:])]
    return {
        "vocab": len(vocab),
        "distinct1": len(vocab) / max(1, sum(map(len, words))),
        "distinct2": len(set(pairs)) / max(1, len(pairs)),
        "unique": len(set(map(tuple, words))) / max(1, len(words)),
    }


def caption_scores(refs, caps):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    tok = PTBTokenizer()
    ref = tok.tokenize({i: [{"caption": s} for s in v] for i, v in enumerate(refs)})
    hyp = tok.tokenize({i: [{"caption": s}] for i, s in enumerate(caps)})
    bleu, _ = Bleu(4).compute_score(ref, hyp)
    cider, each = Cider().compute_score(ref, hyp)
    rouge, _ = Rouge().compute_score(ref, hyp)
    meteor, _ = Meteor().compute_score(ref, hyp)
    scores = {f"bleu{i}": v for i, v in enumerate(bleu, 1)}
    scores.update({"cider": float(cider), "rouge": float(rouge), "meteor": float(meteor)})
    return scores | diversity(caps), np.asarray(each).tolist()
