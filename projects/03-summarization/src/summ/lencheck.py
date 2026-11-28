import numpy as np
from labcore import dump, load

from summ import data
from summ.score import read
from summ.text import words


def main():
    # how often the length prefix is obeyed: per article ordering, and landing inside the training bucket
    cs = load("results/buckets.json")["cuts"]
    n = {}
    for b in data.buckets:
        n[b] = {r["id"]: len(words(r["hyp"])) for r in read(f"runs/ours-{b}-b4/gens.jsonl")}
    ids = list(n["short"])
    x = np.array([[n[b][i] for b in data.buckets] for i in ids])
    out = {
        "n": len(ids),
        "short_lt_medium": float(np.mean(x[:, 0] < x[:, 1])),
        "medium_lt_long": float(np.mean(x[:, 1] < x[:, 2])),
        "strictly_ordered": float(np.mean((x[:, 0] < x[:, 1]) & (x[:, 1] < x[:, 2]))),
        "median_words": {b: float(np.median(x[:, k])) for k, b in enumerate(data.buckets)},
        "in_bucket": {
            b: float(np.mean([data.bucket(v, cs) == b for v in x[:, k]])) for k, b in enumerate(data.buckets)
        },
    }
    print(out)
    dump(out, "results/length.json")


if __name__ == "__main__":
    main()
