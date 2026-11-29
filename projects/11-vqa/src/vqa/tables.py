import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from labcore import dump, load

from .data import read_split, seed
from .metrics import summarize, vqa_score

names = {
    "prior": "Question prior",
    "clip": "CLIP + MLP",
    "vilt": "ViLT",
    "blip": "BLIP",
    "smol": "SmolVLM",
    "quantized": "CLIP + MLP (ONNX)",
}
keys = ("prior", "clip", "vilt", "blip", "smol")
types = ("overall", "yes/no", "number", "other")


def pct(x):
    return f"{100 * x:.1f}"


def interval(values, groups, n=2000):
    rng = np.random.default_rng(seed)
    sums = np.array([sum(values[i] for i in g) for g in groups])
    sizes = np.array([len(g) for g in groups])
    ids = rng.integers(len(groups), size=(n, len(groups)))
    return np.quantile(sums[ids].sum(1) / sizes[ids].sum(1), [0.025, 0.975]).tolist()


def answers_for(run, key, split, rows):
    p = load(run / f"{key}-preds.json")[split]
    if p["ids"] != [r["id"] for r in rows]:
        raise ValueError(f"{key}/{split} predictions have a different sample")
    return p["answers"]


def collect(data, run):
    rows = read_split(data, "test")
    by_image = defaultdict(list)
    for i, r in enumerate(rows):
        by_image[r["image_id"]].append(i)
    groups = list(by_image.values())
    results = {k: load(run / f"{k}.json") for k in (*keys, "quantized")}
    scores = {
        k: np.array(
            [vqa_score(p, r["answers"]) for p, r in zip(answers_for(run, k, "test", rows), rows, strict=True)]
        )
        for k in keys
    }
    for k in keys:
        results[k]["test_ci"] = interval(scores[k], groups)
    labels = load(run / "labels.json")
    oracle = [max(vqa_score(a, r["answers"]) for a in set(r["answers"]) | set(labels)) for r in rows]
    restricted = [max(vqa_score(a, r["answers"]) for a in labels) for r in rows]
    short = [x.rstrip(".?!") for x in answers_for(run, "smol", "test", rows)]
    results["study"] = {
        "train": load(run / "train.json"),
        "export": load(run / "q8/onnx/export.json"),
        "fp32_export": load(run / "onnx/export.json"),
        "q8_train": load(run / "q8/train.json"),
        "q8_transfer": load(run / "quantized-transfer.json"),
        "oracle": float(np.mean(oracle)),
        "vocab_oracle": float(np.mean(restricted)),
        "n_test_images": len(groups),
        "clip_prior_ci": interval(scores["clip"] - scores["prior"], groups),
        "smol_strip_punct": summarize(rows, short)["overall"]["acc"],
    }
    return results


def tex_tables(results, out):
    out.mkdir(parents=True, exist_ok=True)
    end = " " + chr(92) * 2 + "\n"
    main, ood, speed = [], [], []
    for k in keys:
        m = results[k]
        lo, hi = m["test_ci"]
        main.append(
            " & ".join([names[k], *(pct(m["test"][t]["acc"]) for t in types), f"{pct(lo)}--{pct(hi)}"]) + end
        )
        r = m["rephrased"]
        ood.append(
            " & ".join(
                [
                    names[k],
                    pct(m["vizwiz"]["overall"]["acc"]),
                    *(
                        pct(r[t])
                        for t in ("original_acc", "variant_acc", "pair_agreement", "all_agree", "all_correct")
                    ),
                ]
            )
            + end
        )
        speed.append(
            " & ".join(
                [
                    names[k],
                    f"{m['params'] / 1e6:.2f}",
                    f"{m['fp32_mb']:.1f}",
                    f"{m['latency_ms']['p50']:.2f}",
                    f"{m['latency_ms']['p90']:.2f}",
                ]
            )
            + end
        )
    m = results["quantized"]
    speed.append(
        " & ".join(
            [
                names["quantized"],
                "--",
                f"{m['onnx_bytes'] / 1e6:.1f}",
                f"{m['latency_ms']['p50']:.2f}",
                f"{m['latency_ms']['p90']:.2f}",
            ]
        )
        + end
    )
    for name, rows in (("main", main), ("ood", ood), ("speed", speed)):
        (out / f"{name}.tex").write_text("".join(rows))

    s = results["study"]
    t = s["train"]
    c = results["clip"]
    mix = results["quantized"]
    values = {
        "TrainN": f"{t['train_n']:,}",
        "DevN": f"{t['dev_n']:,}",
        "TestImages": s["n_test_images"],
        "Labels": t["labels"],
        "Weights": f"{t['params']:,}",
        "Temp": f"{t['temperature']:.2f}",
        "BestEpoch": t["selected_epoch"],
        "TrainVotes": pct(t["train_vote_coverage"]),
        "TrainRetained": pct(t["train_retained"]),
        "ClipAcc": pct(c["test"]["overall"]["acc"]),
        "PriorAcc": pct(results["prior"]["test"]["overall"]["acc"]),
        "ClipGain": pct(c["test"]["overall"]["acc"] - results["prior"]["test"]["overall"]["acc"]),
        "ShuffledAcc": pct(c["shuffled_images"]["overall"]["acc"]),
        "BlipAcc": pct(results["blip"]["test"]["overall"]["acc"]),
        "SmolAcc": pct(results["smol"]["test"]["overall"]["acc"]),
        "SmolTrim": pct(s["smol_strip_punct"]),
        "OracleAll": pct(s["oracle"]),
        "OracleVocab": pct(s["vocab_oracle"]),
        "QuantAcc": pct(mix["test"]["overall"]["acc"]),
        "TransferAcc": pct(s["q8_transfer"]["test"]["overall"]["acc"]),
        "QuantAgreement": pct(mix["pytorch_agreement"]),
        "HeadMB": f"{s['export']['bytes'] / 1e6:.2f}",
        "OnnxMB": f"{mix['onnx_bytes'] / 1e6:.1f}",
        "ParityError": f"{s['export']['max_logit_error']:.2g}",
        "GainLo": pct(s["clip_prior_ci"][0]),
        "GainHi": pct(s["clip_prior_ci"][1]),
        "YesN": c["test"]["yes/no"]["n"],
        "NumN": c["test"]["number"]["n"],
        "OtherN": c["test"]["other"]["n"],
    }
    (out / "stats.tex").write_text(
        "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in values.items())
    )


def markdown(results):
    rows = [
        "| method | VQAv2 | yes/no | number | other | VizWiz | rephrase agreement |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in keys:
        m = results[k]
        vals = [
            *(m["test"][t]["acc"] for t in types),
            m["vizwiz"]["overall"]["acc"],
            m["rephrased"]["pair_agreement"],
        ]
        rows.append("| " + " | ".join([names[k], *(pct(v) + "%" for v in vals)]) + " |")
    return "\n".join(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--run", type=Path, default=Path("runs"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--tables", type=Path, default=Path("report/tables"))
    p.add_argument("--site", type=Path)
    args = p.parse_args()
    results = collect(args.data, args.run)
    dump(results, args.results / "summary.json")
    tex_tables(results, args.tables)
    if args.site:
        dump({k: results[k] for k in (*keys, "quantized")}, args.site)
    print(markdown(results))


if __name__ == "__main__":
    main()
