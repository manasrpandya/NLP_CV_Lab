# 04 · question answering

extractive question answering on SQuAD 2.0 (questions that may have no answer). pretrained readers are compared
as they are, then a roberta-large reader is distilled into a 39 mb MiniLMv2 student that runs in the browser. long
texts are handled by chunking, retrieving and reading.

- live demo: https://nlp-cv-lab.vercel.app/p/question-answering
- report: [report/report.pdf](report/report.pdf)
- models: [squad2-qa-onnx](https://huggingface.co/manasrpandya/squad2-qa-onnx) (deployed),
  [squad2-qa-student](https://huggingface.co/manasrpandya/squad2-qa-student) (pytorch)

## results

SQuAD 2.0 dev, split by article: every reader's null threshold is tuned on one half (5,740 questions) and the numbers
are on the other half (6,133 questions, about half unanswerable). EM, F1, HasAns and NoAns use the tuned threshold,
"F1 as-is" is the default rule. the bm25 row is entirely as-is: tuned, it just abstains on nearly everything.
distilbert (SQuAD 1.1) was never taught to abstain, so its as-is column (always answers) is how people normally use
it. cpu ms is the median per question on 4 threads.

<!-- res -->
| model | params (m) | size (mb) | cpu ms | EM | F1 | HasAns F1 | NoAns acc | F1 as-is |
|---|---|---|---|---|---|---|---|---|
| bm25 best sentence | -- | -- | -- | 0.2 | 9.8 | 20.0 | 0.0 | 9.8 |
| distilbert (squad 1.1) | 65 | 249 | 92 | 57.0 | 58.5 | 50.9 | 65.6 | 42.4 |
| tinyroberta | 82 | 311 | 93 | 80.4 | 83.4 | 83.9 | 82.9 | 83.0 |
| roberta-base | 124 | 473 | 161 | 81.0 | 83.9 | 81.9 | 85.8 | 83.4 |
| deberta-v3-base | 184 | 701 | 312 | 85.1 | 88.4 | 87.1 | 89.6 | 88.2 |
| roberta-large | 355 | 1352 | 580 | 86.0 | 89.0 | 87.9 | 90.1 | 89.0 |
| minilmv2, hard labels | 40 | -- | -- | 80.0 | 83.0 | 81.9 | 84.1 | 82.6 |
| minilmv2 + kd (ours) | 40 | 156 | 52 | 80.7 | 83.7 | 82.2 | 85.1 | 83.4 |
| minilmv2 + kd, int8 onnx | 40 | 39 | 21 | 80.1 | 83.1 | 81.2 | 85.0 | -- |
<!-- /res -->

## what i found

- the usual SQuAD 1.1 distilbert scores 42.4 as it is, because half the questions have no answer and it always
  gives one.
- the distilled 40m-parameter student (83.7 f1) can't be told apart from roberta-base (83.9) on the same questions.
  int8 onnx is 39 mb, 83.1 f1, 21 ms per question on cpu.
- distillation adds 0.70 f1 over hard labels (paired bootstrap 95% ci [0.06, 1.34], one seed each), a small gain.
- two small logistic fits take the confidence ece from 0.118 to 0.018.
- on long documents, searching first beats reading every chunk (79.9 vs 76.3 f1 for the student, gold paragraph
  82.5): with about 91 chunks per article some irrelevant one often produces a confident wrong span. k was fixed
  at 3 for the demo, the tuning half had k = 1, 2, 3 within noise.
- bm25 beats all-MiniLM-L6-v2 on recall here (SQuAD questions reuse the passage's words), the mix beats both.
- out of domain (MRQA) the readers drop 20 to 25 f1, and the SQuAD threshold makes them abstain on 21-37% of
  questions that all have answers.
- webgpu (fp16) has not been run on a real gpu, headless chrome only offered the wasm (int8) path.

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
uv run python -m qa.runs distilbert tinyroberta roberta-base deberta-base roberta-large
bash scripts/gpu.sh                        # teacher logits, both students (2 h or more on a 4 gb gpu)
uv run python -m qa.evaluate
uv run python -m qa.export                 # onnx + int8 + parity
uv run python -m qa.bench
uv run python -m qa.doc                    # retrieval + long documents
uv run python -m qa.figs && uv run python -m qa.tables
uv run python -m qa.export --push
cd report && tectonic report.tex
```
