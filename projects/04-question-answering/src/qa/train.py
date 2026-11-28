import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from labcore import dump, seed_all

from qa import data, metrics, reader

ck = Path("ckpt")


def feats_train(tok, exs, name, chunk=4000):
    # windows for the training set with start / end token labels (0 = cls = no answer in this window).
    # done in chunks and cached as flat numpy arrays: python lists of offsets for 130k windows need many gb.
    p = data.root / f"train_{name}.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    ids, lens, st, en = [], [], [], []
    for c in range(0, len(exs), chunk):
        part = exs[c : c + chunk]
        fs = reader.featurize(tok, [e["question"] for e in part], [e["context"] for e in part])
        for f in fs:
            e = part[f["ex"]]
            s = en_ = 0
            if e["answers"]:
                a0 = e["starts"][0]
                a1 = a0 + len(e["answers"][0])
                ks = [i for i, o in enumerate(f["offs"]) if o is not None]
                # answer must sit fully inside this window
                if f["offs"][ks[0]][0] <= a0 and f["offs"][ks[-1]][1] >= a1:
                    s = next(i for i in ks if f["offs"][i][1] > a0)
                    en_ = next(i for i in reversed(ks) if f["offs"][i][0] < a1)
            ids.append(np.array(f["ids"], np.int32))
            lens.append(len(f["ids"]))
            st.append(s)
            en.append(en_)
        print(f"featurized {min(c + chunk, len(exs))}/{len(exs)}", flush=True)
    out = {"ids": np.concatenate(ids), "lens": np.array(lens), "st": np.array(st), "en": np.array(en)}
    np.savez(p, **out)
    return out


def offs(lens):
    return np.concatenate([[0], np.cumsum(lens)])


def batches(lens, bs, seed, shuffle=True):
    # shuffle, then sort inside chunks of 50 batches so padding stays small but order still varies
    r = np.random.default_rng(seed)
    ix = r.permutation(len(lens)) if shuffle else np.arange(len(lens))
    out = []
    for i in range(0, len(ix), bs * 50):
        c = ix[i : i + bs * 50]
        c = c[np.argsort(lens[c], kind="stable")]
        out += [c[j : j + bs] for j in range(0, len(c), bs)]
    if shuffle:
        r.shuffle(out)
    return out


def pad_batch(ft, o, ix, pad, extra=()):
    n = int(ft["lens"][ix].max())
    ids = torch.full((len(ix), n), pad, dtype=torch.long)
    am = torch.zeros((len(ix), n), dtype=torch.long)
    ex = [torch.zeros((len(ix), n)) for _ in extra]
    for k, i in enumerate(ix):
        l = int(ft["lens"][i])
        ids[k, :l] = torch.from_numpy(ft["ids"][o[i] : o[i] + l].astype(np.int64))
        am[k, :l] = 1
        for t, a in zip(ex, extra):
            t[k, :l] = torch.from_numpy(a[o[i] : o[i] + l].astype(np.float32))
    return ids, am, ex


@torch.no_grad()
def teacher_logits(name, ft, bs=48):
    # start / end logits of the teacher on every training window, flat float16 like the ids
    from transformers import AutoModelForQuestionAnswering

    p = data.root / "teacher_logits.npz"
    if p.exists():
        z = np.load(p)
        return z["s"], z["e"]
    mdl = AutoModelForQuestionAnswering.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    o = offs(ft["lens"])
    s = np.zeros(len(ft["ids"]), np.float16)
    e = np.zeros(len(ft["ids"]), np.float16)
    bl = batches(ft["lens"], bs, 0, shuffle=False)
    t0 = time.time()
    for n, ix in enumerate(bl):
        ids, am, _ = pad_batch(ft, o, ix, 1)
        r = mdl(input_ids=ids.cuda(), attention_mask=am.cuda())
        a, b = r.start_logits.float().cpu().numpy(), r.end_logits.float().cpu().numpy()
        for k, i in enumerate(ix):
            l = int(ft["lens"][i])
            s[o[i] : o[i] + l], e[o[i] : o[i] + l] = a[k, :l], b[k, :l]
        if n % 200 == 0:
            print(f"teacher {n}/{len(bl)} {time.time() - t0:.0f}s", flush=True)
    np.savez(p, s=s, e=e)
    return s, e


def kd(s, t, am, T):
    # kl between the softened teacher and student distributions over the real (unpadded) positions
    m = am == 0
    ls = F.log_softmax(s.float().masked_fill(m, -1e4) / T, -1)
    pt = F.softmax(t.float().masked_fill(m, -1e4) / T, -1)
    return F.kl_div(ls, pt, reduction="batchmean") * T * T


def evaluate(mdl, tok, ex):
    mdl.eval()
    r = reader.predict(mdl, tok, ex, bs=64)
    mdl.train()
    d = reader.diff(r)
    thr, _ = metrics.tune_thr([x["best"] for x in r], d, [e["answers"] for e in ex])
    return metrics.summary(metrics.pick([x["best"] for x in r], d, thr), [e["answers"] for e in ex]), thr


def main():
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="nreimers/MiniLMv2-L12-H384-distilled-from-RoBERTa-Large")
    ap.add_argument("--teacher", default="deepset/roberta-large-squad2")
    ap.add_argument("--out", default="student")
    ap.add_argument("--hard", action="store_true", help="no distillation, labels only")
    ap.add_argument("--ep", type=int, default=2)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--only-teacher", action="store_true")
    a = ap.parse_args()
    seed_all(0)

    tok = AutoTokenizer.from_pretrained(a.base)
    tr = data.load_squad("train")
    ft = feats_train(tok, tr, "roberta")
    print("train windows", len(ft["lens"]), "tokens", len(ft["ids"]), flush=True)
    ts, te = teacher_logits(a.teacher, ft)
    if a.only_teacher:
        return
    o = offs(ft["lens"])
    dev = data.load_squad("validation")
    tune = data.halves(dev)[0]
    sub = tune[::4]

    mdl = AutoModelForQuestionAnswering.from_pretrained(a.base).cuda().train()
    nd = ["bias", "LayerNorm.weight"]
    gp = [
        {
            "params": [p for n, p in mdl.named_parameters() if not any(x in n for x in nd)],
            "weight_decay": 0.01,
        },
        {"params": [p for n, p in mdl.named_parameters() if any(x in n for x in nd)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(gp, lr=a.lr)
    nb = len(batches(ft["lens"], a.bs, 0))
    tot = nb * a.ep if not a.max_steps else a.max_steps
    wu = int(0.06 * tot)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / wu, max(0.0, (tot - i) / (tot - wu)))
    )
    log, step, t0 = [], 0, time.time()
    for ep in range(a.ep):
        run = 0.0
        for i, ix in enumerate(batches(ft["lens"], a.bs, ep)):
            ids, am, (tsl, tel) = pad_batch(ft, o, ix, tok.pad_token_id, extra=(ts, te))
            ids, am, tsl, tel = ids.cuda(), am.cuda(), tsl.cuda(), tel.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r = mdl(input_ids=ids, attention_mask=am)
            ys = torch.from_numpy(ft["st"][ix]).cuda()
            ye = torch.from_numpy(ft["en"][ix]).cuda()
            m = am == 0
            hard = (
                F.cross_entropy(r.start_logits.float().masked_fill(m, -1e4), ys)
                + F.cross_entropy(r.end_logits.float().masked_fill(m, -1e4), ye)
            ) / 2
            if a.hard:
                loss = hard
            else:
                soft = (kd(r.start_logits, tsl, am, a.temp) + kd(r.end_logits, tel, am, a.temp)) / 2
                loss = a.alpha * hard + (1 - a.alpha) * soft
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            run += loss.item()
            step += 1
            if step % 200 == 0:
                print(
                    f"ep {ep} step {step}/{tot} loss {run / (i + 1):.3f} {time.time() - t0:.0f}s "
                    f"vram {torch.cuda.max_memory_allocated() / 2**30:.2f}g",
                    flush=True,
                )
            if a.max_steps and step >= a.max_steps:
                break
        r_, thr = evaluate(mdl, tok, sub)
        log.append({"ep": ep, "loss": run / (i + 1), "sec": time.time() - t0, **r_, "thr": thr})
        print(log[-1], flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    out = ck / a.out
    mdl.save_pretrained(out)
    tok.save_pretrained(out)
    dump({"args": vars(a), "log": log}, f"results/train_{a.out}.json")


if __name__ == "__main__":
    main()
