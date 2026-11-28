import argparse
from pathlib import Path

from labcore import load


def card_onnx(m, o):
    r = m["ours-int8"]
    return f"""---
license: apache-2.0
datasets: [abisee/cnn_dailymail]
language: [en]
pipeline_tag: summarization
library_name: transformers.js
base_model: facebook/bart-base
tags: [onnx, summarization, bart, cnn-dailymail, length-control]
---

# cnndm-summ-onnx

bart-base fine-tuned on 40k CNN/DailyMail articles with a length prefix (`summarize short: `,
`summarize medium: ` or `summarize long: ` in front of the article), exported to ONNX for transformers.js.
the vocabulary was trimmed from 50,265 to {o["vocab"]:,} tokens (the most frequent ones in the
training data, plus everything bpe needs to build them), which together with int8
quantization brings the model to
{o["onnx_int8"]["mb"]:.0f} mb.

`onnx/encoder_model_quantized.onnx` and `onnx/decoder_model_merged_quantized.onnx` are the int8 files
(`dtype: "q8"` in transformers.js). the pytorch weights (full vocabulary) are in
[cnndm-summ](https://huggingface.co/manasrpandya/cnndm-summ).

results on a fixed random 2,000-article subset of the cnn/dailymail test set, medium prefix: rouge-1
{m["ours-medium-b4"]["rouge1"]:.1f} / rouge-2 {m["ours-medium-b4"]["rouge2"]:.1f} / rouge-lsum
{m["ours-medium-b4"]["rougeLsum"]:.1f} for the pytorch model with beam 4, and
{r["rouge1"]:.1f} / {r["rouge2"]:.1f} / {r["rougeLsum"]:.1f} for these int8 files with
greedy decoding, which is what the demo runs. on a 40 article check the unquantized onnx export gave
the same text as the trimmed pytorch model, so the losses come from trimming and from int8.

```js
import {{ pipeline }} from "@huggingface/transformers";
const s = await pipeline("summarization", "manasrpandya/cnndm-summ-onnx", {{ dtype: "q8" }});
const out = await s("summarize medium: " + article, {{ max_new_tokens: 140, no_repeat_ngram_size: 3 }});
```

only the first 512 tokens of the article are read. the model was trained on news, so other kinds of text work
less well. live demo: https://nlp-cv-lab.vercel.app/p/summarization, code:
https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/03-summarization
"""


def card_pt(m):
    r = m["ours-medium-b4"]
    return f"""---
license: apache-2.0
datasets: [abisee/cnn_dailymail]
language: [en]
pipeline_tag: summarization
base_model: facebook/bart-base
tags: [summarization, bart, cnn-dailymail, length-control]
---

# cnndm-summ

bart-base fine-tuned for one epoch on 40k CNN/DailyMail 3.0.0 articles (fp16, label smoothing 0.1,
input cut at 512 tokens). the input starts with a length prefix: `summarize short: `, `summarize medium: ` or
`summarize long: `, chosen from the tertiles of the reference length (41 and 55 words).

on a fixed random 2,000-article test subset with the medium prefix and beam 4: rouge-1 {r["rouge1"]:.1f},
rouge-2 {r["rouge2"]:.1f}, rouge-lsum {r["rougeLsum"]:.1f}. the browser version (smaller vocabulary, int8)
is in [cnndm-summ-onnx](https://huggingface.co/manasrpandya/cnndm-summ-onnx).

```python
from transformers import pipeline
s = pipeline("summarization", model="manasrpandya/cnndm-summ")
s("summarize medium: " + article, num_beams=4, max_length=142, no_repeat_ngram_size=3)
```

code: https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/03-summarization
"""


# the side experiments: repo -> (run in metrics.json, dataset, what it is)
side = {
    "cnndm-summ-kd8k": (
        "kd8k-medium-b4",
        "abisee/cnn_dailymail",
        "bart-base trained on bart-large-cnn's summaries of 8k CNN/DailyMail articles (sequence-level "
        "distillation), with the length prefix.",
    ),
    "cnndm-summ-gold8k": (
        "gold8k-medium-b4",
        "abisee/cnn_dailymail",
        "the control for cnndm-summ-kd8k: bart-base trained on the human highlights of the same 8k articles.",
    ),
    "xsum-summ": ("xsum-ours", "EdinburghNLP/xsum", "bart-base trained on 20k XSum articles, no prefix."),
}


def card_side(name, m):
    run, ds, what = side[name]
    r = m[run]
    return f"""---
license: apache-2.0
datasets: [{ds}]
language: [en]
pipeline_tag: summarization
base_model: facebook/bart-base
tags: [summarization, bart]
---

# {name}

{what}

on {r["n"]:,} fixed random test articles with beam 4: rouge-1 {r["rouge1"]:.1f}, rouge-2 {r["rouge2"]:.1f},
rouge-lsum {r["rougeLsum"]:.1f}. a side experiment of
[this lab task](https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/03-summarization).
"""


def main():
    from huggingface_hub import HfApi

    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="runs/onnx")
    a = ap.parse_args()
    m, o = load("results/metrics.json"), load("results/onnx.json")
    api = HfApi()
    out = Path(a.onnx)
    (out / "README.md").write_text(card_onnx(m, o))
    repo = "manasrpandya/cnndm-summ-onnx"
    api.create_repo(repo, exist_ok=True)
    keep = [
        "README.md",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "onnx/encoder_model_quantized.onnx",
        "onnx/decoder_model_merged_quantized.onnx",
    ]
    for f in keep:
        api.upload_file(path_or_fileobj=out / f, path_in_repo=f, repo_id=repo)
    api.upload_file(
        path_or_fileobj=card_pt(m).encode(), path_in_repo="README.md", repo_id="manasrpandya/cnndm-summ"
    )
    for name in side:
        api.upload_file(
            path_or_fileobj=card_side(name, m).encode(),
            path_in_repo="README.md",
            repo_id=f"manasrpandya/{name}",
        )
    print("pushed")


if __name__ == "__main__":
    main()
