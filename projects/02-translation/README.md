# english to hindi translation

we compared a GRU with additive attention, a small transformer, the original Marian checkpoint, a fine-tuned copy, and NLLB-200 distilled 600M. both scratch models trained on 45,000 cleaned pairs from the IIT Bombay corpus with the same 5,000-piece SentencePiece vocabulary. the fine-tune updated Marian's last decoder block on 9,000 of those pairs.

[demo](https://nlp-cv-lab.vercel.app/p/translation) · [report](report/report.pdf) · [ONNX weights](https://huggingface.co/manasrpandya/en-hi-mt-onnx)

## results

| model | test set | n | bleu | chrf++ | length ratio | ms/sentence |
| --- | --- | --- | --- | --- | --- | --- |
| Attention GRU | IITB test | 2507 | 0.98 | 13.53 | 1.10 | 2.76 |
| Attention GRU | FLORES-200 devtest | 1012 | 0.90 | 13.33 | 1.05 | 2.61 |
| Scratch Transformer | IITB test | 2507 | 0.84 | 13.29 | 1.04 | 17.92 |
| Scratch Transformer | FLORES-200 devtest | 1012 | 0.56 | 13.25 | 1.02 | 15.84 |
| Original Marian | IITB test | 2507 | 9.89 | 30.80 | 0.93 | 1633.31 |
| Original Marian | FLORES-200 devtest | 1012 | 13.35 | 33.58 | 0.90 | 686.91 |
| Fine-tuned Marian | IITB test | 2507 | 10.86 | 32.65 | 0.93 | 82.38 |
| Fine-tuned Marian | FLORES-200 devtest | 1012 | 15.01 | 36.25 | 0.92 | 74.92 |
| NLLB-200 600M | IITB test | 2507 | 23.36 | 49.03 | 0.99 | 1691.99 |
| NLLB-200 600M | FLORES-200 devtest | 1012 | 30.67 | 54.13 | 0.98 | 705.74 |

BLEU and chrF++ are corpus scores. length is output words divided by reference words. milliseconds per sentence are measured in batches after warm-up. batch size, search width, runtime and device are in the [results](results/).

## run

from this folder in the lab checkout, with python 3.12 and uv installed:

```sh
uv sync
bash scripts/train.sh
uv run python -m mt.eval transformer --batch 40
uv run python -m mt.eval gru --batch 40
uv run python -m mt.eval marian
uv run python -m mt.eval tuned --sweep 520
uv run python -m mt.eval nllb
uv run python -m mt.export
uv run python -m mt.verify
uv run python -m mt.tables
uv run python -m mt.figs
cd report && tectonic report.tex
```

the training script downloads the official IITB splits and the aligned FLORES-200 devtest files, makes the shared tokenizer, and trains the three models. it resumes each run from its last complete epoch in `runs/`. use separate run directories when changing a model or training setup. `mt.eval` writes summary metrics to `results/` and individual predictions to `runs/predictions/`.

for a CPU-only environment, use `uv venv --python 3.12` and `uv pip install --torch-backend=cpu -e . pytest`, then run the python commands with `uv run --no-sync`. running this project from a zip requires the shared [labcore](https://github.com/manasrpandya/NLP_CV_Lab/tree/main/packages/labcore) package. place it at `../../packages/labcore` or install it alongside this package with pip.

the measured NLLB run uses the CTranslate2 int8 conversion of the same 600M checkpoint. to reproduce that runtime, use `uv sync --extra int8`, then:

```sh
hf download mydubber-org/nllb-200-distilled-600M-ct2-int8 \
  --revision 9e63a771e9ec358ef812d2ea149d97e16d5f8cee --local-dir data/nllb-int8
uv run python -m mt.eval nllb --ct2 data/nllb-int8 --batch 16 --threads 2
```

the browser uses greedy decoding so hindi text can appear while it is generated. the published ONNX decoder returns the attention used for the word highlights. the comparison cards use the saved scratch outputs in `results/transformer.json`. in the full lab checkout, run `uv run python -m mt.tables --web ../../web/lib/translation` to regenerate the browser's data from the evaluated models.
