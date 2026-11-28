import numpy as np
from labcore import dump, load

from summ import nli
from summ.metrics import boot, rouge
from summ.score import read, srcs_for


def paired(a, b):
    # mean per-article difference a - b with a bootstrap interval
    x, y = ({r["id"]: r for r in read(f"runs/{n}/gens.jsonl")} for n in (a, b))
    ids = list(x)
    ref = [x[i]["ref"] for i in ids]
    d = rouge(ref, [x[i]["hyp"] for i in ids]) - rouge(ref, [y[i]["hyp"] for i in ids])
    return {
        k: {"diff": float(d[:, j].mean()), "ci": boot(d[:, j])}
        for j, k in enumerate(["rouge1", "rouge2", "rougeLsum"])
    }


def factcheck():
    # how well the nli check finds the summaries with a hand-marked error (the 20 int8 ones in annot.json)
    bad = np.array([any(x) for x in load("results/annot.json")["int8_per_article"]])
    rows = read("runs/ours-int8/gens.jsonl")
    sel = [rows[i] for i in np.random.RandomState(3).permutation(500)[:20]]
    src = srcs_for("cnndm", [r["id"] for r in sel])
    mats = nli.matrices(*nli.load(), src, [r["hyp"] for r in sel])
    worst = np.array([m.max(1).min() for m in mats])
    out = {"n": len(sel), "with_error": int(bad.sum())}
    # the demo's two levels: below 0.5 is shown as weak, below 0.1 as not found
    for name, cut in [("weak_or_worse", 0.5), ("not_found", 0.1)]:
        flag = worst < cut
        out[name] = {
            "flagged": int(flag.sum()),
            "caught": int((flag & bad).sum()),
            "false_alarms": int((flag & ~bad).sum()),
        }
    return out


def main():
    out = {f"{a}_vs_lead3": paired(a, "lead3") for a in ["ours-medium-b4", "ours-medium-greedy", "ours-int8"]}
    out["factcheck"] = factcheck()
    for k, v in out.items():
        print(k, v)
    dump(out, "results/extra.json")


if __name__ == "__main__":
    main()
