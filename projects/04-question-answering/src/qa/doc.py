import argparse
from pathlib import Path

import numpy as np
from labcore import dump, load

from qa import data, metrics, reader, retrieve
from qa.evaluate import fit_conf
from qa.runs import get, readers

kmax = 10
doc_readers = ["student", "roberta-base", "roberta-large"]


def setup(n=600):
    dev = data.load_squad("validation")
    out = []
    for h in data.halves(dev):
        qs, arts = data.doc_questions(h, n)
        out.append((qs, arts))
    return out


def rankings(qs, arts, w=100, st=50, enc=None):
    # chunk each article once, rank its chunks for every question with bm25 / dense / both.
    # returns chunks per article plus {method: [top indices per question]}
    chunks = {t: retrieve.chunk(a["text"], w, st) for t, a in arts.items()}
    rk = {"bm25": [], "dense": [], "hybrid": []}
    cache = {}
    for q in qs:
        t = q["article"]
        if t not in cache:
            cs = chunks[t]
            cache[t] = (
                retrieve.bm25([c["text"] for c in cs]),
                enc.enc([c["text"] for c in cs]) if enc else None,
            )
        b, e = cache[t]
        sb = b.score(q["question"])
        rk["bm25"].append(retrieve.top_k(sb, kmax * 3))
        if enc is not None:
            sd = e @ enc.enc([q["question"]])[0]
            rk["dense"].append(retrieve.top_k(sd, kmax * 3))
            z = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # noqa: E731
            rk["hybrid"].append(retrieve.top_k(z(sb) + z(sd), kmax * 3))
    return chunks, {k: v for k, v in rk.items() if v}


def read_chunks(key, qs, chunks, ranked, k=kmax):
    # run reader over the top-k chunks of every question. returns per question a list of results
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    p = readers[key][0]
    tok = AutoTokenizer.from_pretrained(p)
    mdl = AutoModelForQuestionAnswering.from_pretrained(p).cuda().eval()
    exs, own = [], []
    for i, (q, r) in enumerate(zip(qs, ranked)):
        for j in r[:k]:
            exs.append({"question": q["question"], "context": chunks[q["article"]][j]["text"]})
            own.append((i, int(j)))
    res = reader.predict(mdl, tok, exs, bs=64)
    out = [[] for _ in qs]
    for (i, j), r in zip(own, res):
        out[i].append({"c": j, **r})
    return out


def combine(res, k):
    # best chunk among the first k by (span score - null score). the null decision uses that same difference
    best, d = [], []
    for rs in res:
        rs = rs[:k]
        x = max(rs, key=lambda r: r["score"] - r["null"])
        best.append(x["best"])
        d.append(x["score"] - x["null"])
    return best, np.array(d)


def evaluate(res, qs, k, thr=None):
    g = [q["answers"] for q in qs]
    b, d = combine(res, k)
    t = metrics.tune_thr(b, d, g)[0] if thr is None else thr
    return metrics.summary(metrics.pick(b, d, t), g), t


ks = [1, 2, 3, 5, 10]
wins = [50, 100, 200]


def cache_read(key, name, *a):
    p = data.root / "doc" / f"{key}_{name}.json"
    if p.exists():
        return load(p)
    r = read_chunks(key, *a)
    dump(r, p)
    return r


def browser_calib(method, k, thr, qs):
    # null threshold + confidence fits for both modes of the demo, all from tuning-half questions
    one = load("results/metrics.json")["student"]
    res = load(data.root / "doc" / f"student_{method}_tune.json")
    best = [max(rs[:k], key=lambda r: r["score"] - r["null"]) for rs in res]
    cal = fit_conf(best, [q["answers"] for q in qs], thr)
    return {"one": {"thr": one["thr"], **one["cal"]}, "doc": {"thr": thr, "method": method, "k": k, **cal}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--skip-read", action="store_true")
    a = ap.parse_args()
    enc = retrieve.dense()
    halves = setup(a.n)
    names = ["tune", "test"]
    out = {"n": a.n, "retrieval": {}, "read": {}}

    # retrieval quality for a few window sizes (slow on cpu, so reuse the saved numbers)
    done = Path("results/retrieval.json")
    if done.exists():
        out["retrieval"] = load(done)["retrieval"]
    for (qs, arts), h in zip(halves, names):
        for w in wins if not done.exists() else []:
            ch, rk = rankings(qs, arts, w, w // 2, enc)
            cs = [ch[q["article"]] for q in qs]
            out["retrieval"][f"{h}_{w}"] = {
                m: list(retrieve.recall(r, cs, qs, ks).values()) for m, r in rk.items()
            }
            out["retrieval"][f"{h}_{w}"]["n_chunks"] = float(np.mean([len(c) for c in cs]))
            print(
                h,
                w,
                {m: round(v[3], 3) for m, v in out["retrieval"][f"{h}_{w}"].items() if m != "n_chunks"},
                flush=True,
            )
    if not done.exists():
        dump(out, "results/retrieval.json")
    if a.skip_read:
        return

    # end to end: read the top-10 chunks of each method, then evaluate any k from that list
    rk100 = {h: rankings(qs, arts, 100, 50, enc) for (qs, arts), h in zip(halves, names)}
    for key in doc_readers:
        for m in ["bm25", "dense", "hybrid"]:
            rs = {}
            for (qs, _), h in zip(halves, names):
                ch, rk = rk100[h]
                rs[h] = cache_read(key, f"{m}_{h}", qs, ch, rk[m]), qs
            for k in ks:
                rt, thr = evaluate(rs["tune"][0], rs["tune"][1], k)
                r, _ = evaluate(rs["test"][0], rs["test"][1], k, thr)
                out["read"][f"{key}|{m}|{k}"] = {**r, "thr": thr, "tune_f1": rt["f1"]}
            print(key, m, {k: round(out["read"][f"{key}|{m}|{k}"]["f1"], 1) for k in ks}, flush=True)
    # same questions with only the gold paragraph (the usual squad setting) and with every chunk read
    out["oracle"], out["all"] = {}, {}
    for key in doc_readers:
        dv = {x["id"]: x for x in get(key, "dev")}
        r = []
        for qs, _ in halves:
            res = [dv[q["id"]] for q in qs]
            b = [x["best"] for x in res]
            d = np.array([x["score"] - x["null"] for x in res])
            r.append((b, d, [q["answers"] for q in qs]))
        thr = metrics.tune_thr(*r[0])[0]
        out["oracle"][key] = metrics.summary(metrics.pick(r[1][0], r[1][1], thr), r[1][2])["f1"]
    for key in ["student", "roberta-base"]:
        rs = {}
        for (qs, arts), h in zip(halves, names):
            ch, _ = rankings(qs, arts, 100, 50, None)
            allr = [list(range(len(ch[q["article"]]))) for q in qs]
            rs[h] = cache_read(key, f"all_{h}", qs, ch, allr, 10**6), qs
        k = 10**6
        _, thr = evaluate(rs["tune"][0], rs["tune"][1], k)
        out["all"][key] = evaluate(rs["test"][0], rs["test"][1], k, thr)[0]["f1"]
        print(key, "read all", round(out["all"][key], 1), flush=True)
    # setting for the browser. on the tuning half k = 1..3 are within noise, so k is fixed at 3 (the demo can
    # then show other candidates) and only the search method is picked there
    k = 3
    m = max(["bm25", "dense", "hybrid"], key=lambda m: out["read"][f"student|{m}|{k}"]["tune_f1"])
    out["site_method"], out["site_k"] = m, k
    dump(out, "results/doc.json")
    dump(browser_calib(m, k, out["read"][f"student|{m}|{k}"]["thr"], halves[0][0]), "results/calib.json")


if __name__ == "__main__":
    main()
