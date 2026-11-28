import argparse
from pathlib import Path

from labcore import dump

from summ.metrics import rouge
from summ.names import main as order
from summ.score import read


def main():
    # pegasus only covers the first rows of the subset, so score every run on exactly those too
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--res", default="results/head.json")
    a = ap.parse_args()
    ids = [r["id"] for r in read(Path(a.runs) / "pegasus-cnndm" / "gens.jsonl")]
    out = {}
    for k in order:
        by = {r["id"]: r for r in read(Path(a.runs) / k / "gens.jsonl")}
        rows = [by[i] for i in ids]
        v = rouge([r["ref"] for r in rows], [r["hyp"] for r in rows]).mean(0)
        out[k] = {"n": len(rows), "rouge1": v[0], "rouge2": v[1], "rougeLsum": v[2]}
        print(k, {x: round(float(y), 2) for x, y in out[k].items()})
    dump(out, a.res)


if __name__ == "__main__":
    main()
