# grammar error detection and correction

an ELECTRA-small tagger marks words that may need fixing. a T5-small corrector rewrites the sentence, either on every sentence or only where the tagger finds a possible error. the browser shows a word diff with per-edit accept and reject controls.

[demo](https://nlp-cv-lab.vercel.app/p/grammar-correction) · [report](report/report.pdf) · [detector ONNX](https://huggingface.co/manasrpandya/gec-detector-onnx) · [corrector ONNX](https://huggingface.co/manasrpandya/gec-corrector-onnx)

## results

BEA-2019 development (4,384 sentences), JFLEG test (747 sentences), and clean text (BEA sentences with no annotated edits). scores are on a 0–100 scale.

<!-- res -->
| method | BEA precision | recall | F0.5 | JFLEG GLEU | clean changed |
| --- | --- | --- | --- | --- | --- |
| copy input | 0.0 | 0.0 | 0.0 | 40.7 | 0.0 |
| symspell + rules | 54.3 | 4.7 | 17.5 | 47.3 | 3.1 |
| pretrained T5 | 54.6 | 36.0 | 49.5 | 59.9 | 19.6 |
| fine-tuned T5 | 54.4 | 39.5 | 50.6 | 60.2 | 17.4 |
| fine-tuned T5 + gate | 56.2 | 34.2 | 49.8 | 59.0 | 7.0 |
<!-- /res -->

the run configuration, edit counts, threshold sweeps and per-type precision, recall and F0.5 are in [results](results/). BEA development and JFLEG test stay out of training and threshold selection.

## reproduce

from this project directory, with Python 3.12 and uv:

```sh
uv sync
uv run python -m gec.data
uv run python -m gec.train detect --epochs 3 --n 18000 --bs 24
uv run python -m gec.train correct --epochs 2 --n 24000 --bs 20
for method in detector rules pretrained tuned score; do
  uv run python -m gec.evaluate "$method"
done
for task in detect correct; do
  uv run python -m gec.export "$task"
  uv run python -m gec.verify "$task"
  cp "runs/$task/train.json" "results/train_$task.json"
done
uv run python -m gec.tables
uv run python -m gec.figs
(cd report && tectonic report.tex)
```

on a shared machine, run each GPU train and inference command under the site's GPU lock. add `--device cpu` to evaluate without CUDA. inference is cached under `runs/pred`; use `--refresh` or a new `--cache` when changing the model, seed, or decoding settings. `scripts/colab.sh` is the resumable queue, after installing the project and logging in to the Hugging Face Hub on the VM. completed checkpoints are pulled by repo id and uploaded after each run.

the original BEA archive is fetched from Cambridge so M2 edit types and spans are available. the W&I dataset is credited to Yannakoudakis et al. (2018). the LOCNESS development essays are credited to the Centre for English Corpus Linguistics, Université catholique de Louvain, Belgium. JFLEG is fetched from its authors' repository. dataset files and sentence predictions stay local.

```sh
uv run pytest -q
```
