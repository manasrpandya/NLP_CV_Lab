# 04 · question answering

extractive question answering on SQuAD 2.0 (questions that may have no answer). pretrained readers are compared
as they are, then a roberta-large reader is distilled into a 41 mb MiniLMv2 student that runs in the browser. long
texts are handled by chunking, retrieving and reading.

- live demo: https://nlp-cv-lab.vercel.app/p/question-answering
- report: [report/report.pdf](report/report.pdf)
- models: [squad2-qa-onnx](https://huggingface.co/manasrpandya/squad2-qa-onnx) (deployed),
  [squad2-qa-student](https://huggingface.co/manasrpandya/squad2-qa-student) (pytorch)

## results

SQuAD 2.0 dev, split by article: every reader's null threshold is tuned on one half (5,740 questions) and the numbers
are on the other half (6,133 questions). the first two rows cannot abstain, so they are reported as they are. cpu ms
is the median per question on 4 threads.

<!-- res -->
<!-- /res -->

<!-- more -->

## layout

```
src/qa/data.py       squad 2.0, mrqa out-of-domain sets, dev halves split by article, article regrouping
src/qa/metrics.py    official squad em / f1, null threshold tuning, ece, bootstrap
src/qa/reader.py     windowing, start / end logits, span decoding with the null score
src/qa/runs.py       run every pretrained reader (and the students) on every set, cache n-best lists
src/qa/train.py      student fine-tuning with distillation from the roberta-large logits
src/qa/retrieve.py   chunking, bm25, bi-encoder, recall@k, sentence-level baseline
src/qa/doc.py        long-document experiments (retrieve then read)
src/qa/evaluate.py   predictions -> results/metrics.json (thresholds, ood, calibration)
src/qa/export.py     optimum onnx export, int8 / fp16, parity, hub push
src/qa/bench.py      cpu latency + size
src/qa/figs.py       report figures
src/qa/tables.py     readme / report / site tables from the json
scripts/gpu.sh       the gpu queue that was run
```

## how to run

```sh
uv sync
uv run pytest -q

uv run python scripts/get_models.py        # prefetch the pretrained readers
bash scripts/gpu.sh                        # readers, teacher logits, student (about 2 h on a 4 gb gpu)
uv run python -m qa.evaluate
uv run python -m qa.export                 # onnx + int8 + parity
uv run python -m qa.bench
uv run python -m qa.doc                    # retrieval + long documents
uv run python -m qa.figs && uv run python -m qa.tables
uv run python -m qa.export --push
cd report && tectonic report.tex
```
