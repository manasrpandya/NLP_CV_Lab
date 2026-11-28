# 03 · text summarization

lab task 03. we compare extractive baselines (lead-3, textrank) with pretrained summarizers (distilbart,
bart-large-cnn, pegasus), fine-tune our own bart-base on CNN/DailyMail with a short / medium / long length
prefix, shrink it to run in a browser, and score everything for overlap with human summaries and for
sticking to the facts.

- live demo: https://nlp-cv-lab.vercel.app/p/summarization (textrank in js, our int8 model through
  transformers.js with streaming and a length switch, and an in-browser fact check)
- models: https://huggingface.co/manasrpandya/cnndm-summ-onnx (browser, 137 mb) and
  https://huggingface.co/manasrpandya/cnndm-summ (pytorch)
- generated summaries: https://huggingface.co/datasets/manasrpandya/cnndm-summ-runs
- report: [report/report.pdf](report/report.pdf)
- code: https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/03-summarization

## results

CNN/DailyMail, a fixed random 2,000 test articles (pegasus only the first 300 of them, which are mostly CNN
stories, so compare it using `results/head.json`). faithful = share of summary sentences entailed by a source
sentence (deberta-v3-xsmall, first 500 articles). all numbers come from `results/*.json`.

<!-- tab -->
| method | params | rouge-1 | rouge-2 | rouge-lsum | bertscore | faithful | novel bigrams | words |
|---|---|---|---|---|---|---|---|---|
| lead-3 | - | 39.8 | 17.2 | 35.9 | 86.9 | 99 | 0 | 78 |
| textrank, 3 sentences | - | 35.2 | 14.1 | 31.5 | 86.4 | 99 | 2 | 81 |
| distilbart-cnn-12-6 | 306 | 44.1 | 21.1 | 40.8 | 88.3 | 53 | 13 | 70 |
| pegasus-large (300 articles) | 568 | 41.9 | 20.8 | 38.9 | 88.7 | 55 | 24 | 40 |
| bart-large-cnn | 406 | 43.7 | 20.9 | 40.6 | 88.0 | 75 | 10 | 65 |
| ours, beam 4 | 139 | 40.5 | 18.0 | 37.1 | 88.1 | 61 | 6 | 57 |
| ours, greedy | 139 | 40.3 | 17.8 | 37.3 | 88.2 | 58 | 13 | 54 |
| ours, int8 onnx, greedy (browser) | 139 | 39.1 | 16.8 | 36.4 | 88.1 | 55 | 22 | 48 |
<!-- /tab -->

the short version:

- with beam 4 our 139M model beats lead-3 by a small but real margin (+0.75 rouge-1, paired bootstrap) and
  stays about 3 points behind bart-large-cnn.
- the browser version (trimmed vocabulary, int8, greedy) does **not** keep that: rouge-1 39.1, a bit under
  lead-3's 39.8. in a hand read of 20 summaries only 7 had no factual error, against 19 with the full model
  and beam 4. don't trust it without checking against the source.
- the nli fact check flagged 12 of the 13 faulty ones, but also 4 of the 7 good ones (2 at its stricter level).
- the faithfulness score rewards copying: lead-3 gets 99 and the human highlights only 41.
- the length prefix works: median 41 / 56 / 77 words, strictly ordered on 91% of articles.
- distilling from bart-large-cnn did not improve rouge, it mainly made the model copy more.
- the onnx export matches the trimmed pytorch model exactly (40 article check), so the browser losses come
  from vocabulary trimming and int8.

## layout

```
src/summ/
  data.py        datasets, fixed subsets, length buckets and prefixes
  extractive.py  lead-n and textrank
  baselines.py   writes the extractive runs
  train.py       fine-tuning (length prefix, optional distillation targets)
  gen.py         batched generation for any seq2seq checkpoint
  score.py       rouge, bertscore, novel bigrams, nli faithfulness -> results/metrics.json
  metrics.py, nli.py, text.py   the metric helpers and the sentence splitter
  trim.py        vocabulary trimming
  export.py      onnx export, int8, merged decoder, and a small greedy runner
  check.py       onnx against pytorch -> results/onnx.json
  trimcheck.py   is the onnx gap the trim or the export?
  onnxgen.py     summaries from the int8 model the demo runs
  head.py        rouge on the 300 articles pegasus covers
  lencheck.py    does the length prefix get obeyed
  extra.py       paired bootstrap against lead-3, fact check against the hand labels
  bench.py       cpu time per summary
  figs.py, tables.py, webdata.py, names.py   report figures and tables, site json
  hub.py         onnx upload and model cards
scripts/         resumable colab queue and scoring script
tests/           metrics, sentence splitter and prefixes, vocabulary trim, tiny-model onnx parity
results/         json results and the hand annotations (annot.json)
```

## how to run

needs python 3.12 and [uv](https://docs.astral.sh/uv/). training and generation want a gpu (a colab t4 is
enough), the rest runs on a laptop.

```sh
uv sync
bash scripts/colab.sh                              # training + generation, skips what is on the hub
bash scripts/score.sh                              # scores every run
uv run python -m summ.trim --k 18000
uv run python -m summ.export --src runs/trimmed
uv run python -m summ.check
uv run python -m summ.onnxgen && uv run python -m summ.score ours-int8
uv run python -m summ.head && uv run python -m summ.lencheck && uv run python -m summ.extra
uv run python -m summ.figs && uv run python -m summ.tables && uv run python -m summ.webdata
uv run pytest -q
cd report && tectonic report.tex
```
