from argparse import Namespace
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from errant.commands.compare_m2 import evaluate_edits, merge_dict
from spacy.tokens import Doc

opts = Namespace(verbose=False, beta=0.5)


def prf(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "p": tp / (tp + fp) if tp + fp else 0.0,
        "r": tp / (tp + fn) if tp + fn else 0.0,
        "f05": 1.25 * tp / (1.25 * tp + fp + 0.25 * fn) if tp + fp + fn else 0.0,
    }


def token_metrics(rows, scores, threshold):
    counts = Counter()
    for row, probs in zip(rows, scores, strict=True):
        for i, label in enumerate(row.labels()):
            positive = i < len(probs) and probs[i] >= threshold
            if positive:
                counts["tp" if label else "fp"] += 1
            elif label:
                counts["fn"] += 1
    return prf(counts["tp"], counts["fp"], counts["fn"])


def edits_dict(edits):
    result = {}
    for start, end, kind, replacement in edits:
        result.setdefault((start, end, replacement), []).append(kind)
    return result


def gold_dict(row):
    return {i: edits_dict(edits) for i, edits in row.edits.items()} or {0: {}}


def annotate(ann, rows, predictions):
    changed = [
        i
        for i, (r, pred) in enumerate(zip(rows, predictions, strict=True))
        if " ".join(pred.split()) != " ".join(r.source.split())
    ]
    sources = ann.nlp.pipe(Doc(ann.nlp.vocab, words=rows[i].words) for i in changed)
    targets = ann.nlp.pipe(predictions[i] for i in changed)
    out = [{} for _ in rows]
    for i, src, dst in zip(changed, sources, targets, strict=True):
        out[i] = edits_dict([(e.o_start, e.o_end, e.type, e.c_str) for e in ann.annotate(src, dst)])
    return out


def correction(rows, predictions, hypotheses, mask=None):
    counts = Counter()
    cats = {}
    clean = rewritten = processed = 0
    for i, (row, pred, hyp) in enumerate(zip(rows, predictions, hypotheses, strict=True)):
        on = mask is None or mask[i]
        processed += on
        gold = gold_dict(row)
        count, by_type = evaluate_edits({0: hyp if on else {}}, gold, counts, i, "", opts)
        counts.update(count)
        cats = merge_dict(cats, by_type)
        if all(not edits for edits in gold.values()):
            clean += 1
            rewritten += on and pred != row.source
    types = {}
    for kind, cnt in sorted(cats.items()):
        short = kind.split(":", 1)[-1]
        types[short] = [a + b for a, b in zip(types.get(short, [0, 0, 0]), cnt, strict=True)]
    return {
        **prf(counts["tp"], counts["fp"], counts["fn"]),
        "overcorrection": rewritten / clean if clean else None,
        "clean": clean,
        "clean_changed": rewritten,
        "sentences": len(rows),
        "sentences_sent_to_model": processed,
        "types": {kind: prf(*cnt) for kind, cnt in types.items()},
    }


def corpus_gleu(scorer, source, refs, predictions, tmp):
    spec = spec_from_file_location("jfleg_gleu", scorer)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    hyp = Path(tmp) / "hyp.txt"
    hyp.write_text("\n".join(predictions) + "\n", encoding="utf-8")
    gleu = mod.GLEU(4)
    gleu.load_sources(source)
    gleu.load_references(refs)
    ((mean, sd, _),) = gleu.run_iterations(source=str(source), hypothesis=str(hyp), per_sent=False)
    return {"mean": float(mean), "ref_sd": float(sd)}
