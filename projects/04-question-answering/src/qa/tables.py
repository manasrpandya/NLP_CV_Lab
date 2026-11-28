import re
from pathlib import Path

import numpy as np
from labcore import dump, load

from qa import data, metrics
from qa import evaluate as ev
from qa.runs import get

order = [
    "baseline",
    "distilbert",
    "tinyroberta",
    "roberta-base",
    "deberta-base",
    "roberta-large",
    "student-hard",
    "student",
    "student-int8",
]
# report uses normal capitalisation, the readme and site keep the lowercase labels
cap = {
    "baseline": "BM25 best sentence",
    "distilbert": "DistilBERT (SQuAD 1.1)",
    "tinyroberta": "TinyRoBERTa",
    "roberta-base": "RoBERTa-base",
    "deberta-base": "DeBERTa-v3-base",
    "roberta-large": "RoBERTa-large",
    "student-hard": "MiniLMv2, hard labels",
    "student": "MiniLMv2 + KD (ours)",
    "student-int8": "MiniLMv2 + KD, int8 ONNX",
}
low = {
    "baseline": "bm25 best sentence",
    "distilbert": "distilbert (squad 1.1)",
    "tinyroberta": "tinyroberta",
    "roberta-base": "roberta-base",
    "deberta-base": "deberta-v3-base",
    "roberta-large": "roberta-large",
    "student-hard": "minilmv2, hard labels",
    "student": "minilmv2 + kd (ours)",
    "student-int8": "minilmv2 + kd, int8 onnx",
}
site = Path("../../web/lib/question-answering/data.json")
no_null = {"baseline", "distilbert"}  # cannot say "no answer" on their own
sets = data.ood_sets


def tex_esc(s):
    s = s.replace("\\", " ").replace("&", r"\&").replace("%", r"\%").replace("$", r"\$").replace("#", r"\#")
    return s.replace("_", r"\_").replace("{", r"\{").replace("}", r"\}").replace("~", " ").replace("^", " ")


def stats(m, b, o):
    # one flat record per ladder row. the int8 row comes from onnx.json, same threshold as the torch student
    rows = {}
    for k in order:
        if k == "student-int8":
            if "test_int8" not in o:
                continue
            t = o["test_int8"]
            rows[k] = {
                "em": t["em"],
                "f1": t["f1"],
                "has_f1": t["has_f1"],
                "no_acc": t["no_acc"],
                "asis_f1": None,
                "params_m": m["student"]["params_m"],
                "mb": b.get("onnx-int8", {}).get("mb"),
                "ms": b.get("onnx-int8", {}).get("ms"),
                "ood": None,
            }
            continue
        if k not in m:
            continue
        r = m[k]
        t = r["asis"] if k == "baseline" else r["tuned"]
        bb = b.get(k, {})
        rows[k] = {
            "em": t["em"],
            "f1": t["f1"],
            "has_f1": t.get("has_f1", np.nan),
            "no_acc": t.get("no_acc", np.nan),
            "asis_f1": r["asis"]["f1"],
            "params_m": r.get("params_m"),
            "mb": bb.get("mb"),
            "ms": bb.get("ms"),
            "ood": {s: r["ood"][s]["forced"]["f1"] for s in sets}
            if "ood" in r and k != "baseline"
            else {s: r["ood"][s]["forced"]["f1"] for s in sets},
        }
        if k not in ("baseline",):
            rows[k]["f1_ci"] = r["tuned"]["f1_ci"]
            rows[k]["ece_raw"], rows[k]["ece_cal"] = r["ece_raw"], r["ece_cal"]
            rows[k]["thr"] = r["thr"]
    return rows


def fm(x, d=1):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def tex_main(rows, m):
    ls = []
    best = max(r["f1"] for k, r in rows.items() if k != "student-int8")
    for k in order:
        if k not in rows:
            continue
        r = rows[k]
        f = fm(r["f1"])
        f = rf"\textbf{{{f}}}" if r["f1"] == best else f
        cells = [cap[k], *(fm(r[c], 0) for c in ("params_m", "mb", "ms")), fm(r["em"]), f]
        cells += [fm(r[c]) for c in ("has_f1", "no_acc", "asis_f1")]
        ls.append(" & ".join(cells) + " \\\\")
    return "\n".join(ls) + "\n"


def tex_ood(rows, m):
    ls = []
    for k in order:
        if k not in rows or k in ("student-int8", "student-hard") or not rows[k]["ood"]:
            continue
        r = rows[k]
        o = r["ood"]
        ab = np.mean([m[k]["ood"][s]["abstain"] for s in sets]) if k != "baseline" else np.nan
        th = np.mean([m[k]["ood"][s]["thr"]["f1"] for s in sets]) if k != "baseline" else np.nan
        sq = r["has_f1"] if k != "baseline" else m[k]["asis"].get("has_f1")
        ls.append(
            f"{cap[k]} & {fm(sq)} & "
            + " & ".join(fm(o[s]) for s in sets)
            + f" & {fm(np.mean(list(o.values())))} & {fm(th)} & {fm(ab, 0)} \\\\"
        )
    return "\n".join(ls) + "\n"


def tex_doc(d):
    ls = []
    for key in ["student", "roberta-base", "roberta-large"]:
        g = lambda m, k, key=key: d["read"].get(f"{key}|{m}|{k}", {}).get("f1")  # noqa: E731
        ls.append(
            f"{cap[key]} & {fm(d['oracle'].get(key))} & {fm(d['all'].get(key))} & {fm(g('bm25', 3))} & "
            f"{fm(g('dense', 3))} & {fm(g('hybrid', 3))} & {fm(g('hybrid', 5))} \\\\"
        )
    return "\n".join(ls) + "\n"


def tex_recall(r):
    ls = []
    nm = {"bm25": "BM25", "dense": "MiniLM", "hybrid": "BM25 + MiniLM"}
    for w in [50, 100, 200]:
        d = r["retrieval"][f"test_{w}"]
        for i, mth in enumerate(["bm25", "dense", "hybrid"]):
            v = d[mth]  # recall at k = 1, 2, 3, 5, 10
            ls.append(
                f"{w if i == 0 else ''} & {nm[mth]} & {v[0]:.3f} & {v[2]:.3f} & {v[3]:.3f} & {v[4]:.3f} \\\\"
            )
        if w != 200:
            ls.append(r"\midrule")
    return "\n".join(ls) + "\n"


def tex_ablate(rows, tr, o):
    ls = []
    for k, nm in [
        ("student-hard", "Hard labels only"),
        ("student", "Hard labels + distillation"),
    ]:
        if k in rows:
            r = rows[k]
            ls.append(f"{nm} & {fm(r['em'])} & {fm(r['f1'])} & {fm(r['has_f1'])} & {fm(r['no_acc'])} \\\\")
    if "student-int8" in rows:
        r = rows["student-int8"]
        cells = ["Distilled, int8 ONNX", *(fm(r[c]) for c in ("em", "f1", "has_f1", "no_acc"))]
        ls.append(" & ".join(cells) + " \\\\")
    return "\n".join(ls) + "\n"


def tex_ece(rows):
    ls = []
    for k in order:
        r = rows.get(k, {})
        if r.get("ece_raw") is not None:
            cells = [cap[k], f"{r['thr']:.2f}", f"{r['ece_raw']:.3f}", f"{r['ece_cal']:.3f}"]
            ls.append(" & ".join(cells) + " \\\\")
    return "\n".join(ls) + "\n"


def md(rows):
    ls = [
        "| model | params (m) | size (mb) | cpu ms | EM | F1 | HasAns F1 | NoAns acc | F1 as-is |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k in order:
        if k not in rows:
            continue
        r = rows[k]
        ls.append(
            f"| {low[k]} | {fm(r['params_m'], 0)} | {fm(r['mb'], 0)} | {fm(r['ms'], 0)} | {fm(r['em'])} | "
            f"{fm(r['f1'])} | {fm(r['has_f1'])} | {fm(r['no_acc'])} | {fm(r['asis_f1'])} |"
        )
    return "\n".join(ls)


def examples(m, n=3):
    # worked examples from the held-out half: confident right and wrong answers, and abstentions
    dev = data.load_squad("validation")
    tune, test = data.halves(dev)
    by = {e["id"]: e for e in test}
    r = [x for x in get("student", "dev") if x["id"] in by]
    ex = [by[x["id"]] for x in r]
    thr, cal = m["student"]["thr"], m["student"]["cal"]
    p, found = ev.conf(r, thr, cal)
    g = [e["answers"] for e in ex]
    pred = metrics.pick([x["best"] for x in r], ev.arrs(r)[1], thr)
    _, f = metrics.scores(pred, g)
    has = np.array([len(x) > 0 for x in g])
    rng = np.random.default_rng(1)

    def choose(mask, k=n):
        ix = np.flatnonzero(mask)
        return list(rng.choice(ix, min(k, len(ix)), replace=False)) if len(ix) else []

    sel = [
        ("Right answer", choose(has & found & (f == 1) & (p > 0.9))),
        ("Confident but wrong", choose(has & found & (f < 0.5) & (p > 0.7))),
        ("Answered, but nothing to answer", choose(~has & found & (p > 0.6))),
        ("Correctly abstained", choose(~has & ~found & (p > 0.8))),
        ("Abstained, but answerable", choose(has & ~found & (p > 0.6))),
    ]
    out = []
    for nm, ix in sel:
        for i in ix:
            gold = g[i][0] if g[i] else "(no answer)"
            guess = pred[i] if pred[i] else "(no answer)"
            out.append((nm, ex[i]["question"], gold, guess, p[i]))
    return out


def tex_examples(es):
    ls, last = [], None
    for nm, q, g, pr, p in es:
        if nm != last:
            ls.append(rf"\midrule\multicolumn{{4}}{{l}}{{\emph{{{nm}}}}} \\")
            last = nm
        ls.append(f"{tex_esc(q)} & {tex_esc(g[:40])} & {tex_esc(pr[:40])} & {p:.2f} \\\\")
    return "\n".join(ls).replace("\\midrule", "", 1) + "\n"


def main():
    m = load("results/metrics.json")
    b = load("results/bench.json") if Path("results/bench.json").exists() else {}
    o = load("results/onnx.json") if Path("results/onnx.json").exists() else {}
    rows = stats(m, b, o)
    t = md(rows)
    print(t)
    p = Path("README.md")
    if p.exists():
        s = p.read_text()
        s = re.sub(r"<!-- res -->.*<!-- /res -->", f"<!-- res -->\n{t}\n<!-- /res -->", s, flags=re.S)
        p.write_text(s)
    tb = Path("report/tables")
    tb.mkdir(parents=True, exist_ok=True)
    (tb / "main.tex").write_text(tex_main(rows, m))
    (tb / "ece.tex").write_text(tex_ece(rows))
    (tb / "ood.tex").write_text(tex_ood(rows, m))
    (tb / "ablate.tex").write_text(tex_ablate(rows, None, o))
    d = load("results/doc.json") if Path("results/doc.json").exists() else None
    if Path("results/retrieval.json").exists():
        (tb / "recall.tex").write_text(tex_recall(load("results/retrieval.json")))
    if d and "oracle" in d:
        (tb / "doc.tex").write_text(tex_doc(d))
    (tb / "examples.tex").write_text(tex_examples(examples(m)))

    # site data: plain numbers for the bars and the full table
    srow = []
    for k in order:
        if k not in rows or k == "student-hard":
            continue
        r = rows[k]
        ood = r["ood"] or rows["student"]["ood"]
        srow.append(
            {
                "k": k,
                "label": low[k],
                "params_m": r["params_m"] or 0,
                "mb": r["mb"] or 0,
                "ms": r["ms"] or 0,
                "em": r["em"],
                "f1": r["f1"],
                "has_f1": r["has_f1"] if not np.isnan(r["has_f1"]) else 0,
                "no_acc": r["no_acc"] if not np.isnan(r["no_acc"]) else 0,
                "f1_ci": r.get("f1_ci", []),
                "main_f1": r["f1"] if k != "distilbert" else r["asis_f1"],
                "ood": ood,
                "ood_f1": float(np.mean(list(ood.values()))),
                "ece_raw": r.get("ece_raw", 0),
                "ece_cal": r.get("ece_cal", 0),
            }
        )
    site_d = {"rows": srow}
    if d and "oracle" in d:
        rk = load("results/retrieval.json")["retrieval"]["test_100"]
        site_d["recall"] = {"ks": [1, 2, 3, 5, 10], **{k: rk[k] for k in ["bm25", "dense", "hybrid"]}}
        k = d.get("site_k", 3)
        drows = []
        for key in ["student", "roberta-base", "roberta-large"]:
            g = lambda mth, key=key: d["read"][f"{key}|{mth}|{k}"]["f1"]  # noqa: E731
            drows.append(
                {
                    "k": key,
                    "label": low[key],
                    "oracle": d["oracle"][key],
                    "all": d["all"].get(key),
                    "bm25": g("bm25"),
                    "dense": g("dense"),
                    "hybrid": g("hybrid"),
                }
            )
        site_d["doc"] = {"rows": drows, "k": k, "method": d.get("site_method", "hybrid"), "reader": "student"}
    dump(site_d, site)


if __name__ == "__main__":
    main()
