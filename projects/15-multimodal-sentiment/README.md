# 15 · multimodal sentiment analysis

i compared a caption classifier, a photo classifier, equal and tuned late fusion, early fusion,
and a learned gate on MVSA-Single. the gate picks a caption/photo blend for each post.
all the classifiers are trained on cached features from frozen encoders.

[demo](https://nlp-cv-lab.vercel.app/p/multimodal-sentiment) ·
[report](report/report.pdf) ·
[ONNX head](https://huggingface.co/manasrpandya/mvsa-fusion-onnx)

## results

<!-- results -->
| method | accuracy | macro-f1 | agree f1 | disagree f1 |
|---|---:|---:|---:|---:|
| caption only | 0.568 | 0.505 | 0.774 | 0.277 |
| image only | 0.672 | 0.618 | 0.774 | 0.471 |
| equal late fusion | 0.729 | 0.666 | 0.774 | 0.554 |
| tuned late fusion | 0.718 | 0.658 | 0.774 | 0.543 |
| early CLIP fusion | 0.732 | 0.654 | 0.764 | 0.541 |
| early fusion + RoBERTa | 0.747 | 0.685 | 0.804 | 0.560 |
| gated fusion | 0.721 | 0.655 | 0.774 | 0.526 |
| gate, zero caption | 0.692 | 0.560 | 0.708 | 0.410 |
| gate, zero image | 0.612 | 0.368 | 0.369 | 0.363 |
<!-- /results -->

matched early fusion had the highest test macro-F1. the gate beat either standalone model, while the equal blend
had the higher point estimate overall and on model disagreements.

the agree and disagree groups come from the two standalone predictions on the same test posts.
the separate modality annotations, per-class metrics, bootstrap intervals, and gate histograms
are in [results/metrics.json](results/metrics.json). the zero-input rows rerun the gate with
one modality's features zeroed.

## reproduce

run these commands from the project directory with python 3.12 and uv.

```sh
uv sync
uv run python -m mms.data
uv run python -m mms.features tweet
uv run python -m mms.features caption
uv run python -m mms.features image --batch-size 24
uv run python -m mms.train
uv run python -m mms.export
uv run python -m mms.figs
uv run python -m mms.tables
(cd report && tectonic report.tex)
uv run pytest -q
```

pass `--device cpu` to the feature commands if you have no CUDA GPU. each command saves a
separate cache file and skips an encoder whose cache matches the pair IDs. the heads train on the
CPU. the archive and caches stay in `data/`, and the head weights and its ONNX export go in `runs/`.
from the full repository, add
`--site ../../web/lib/multimodal-sentiment/results.json` to the tables command to refresh the demo chart.

the pair loader combines the [MVSA-Single media mirror](https://huggingface.co/datasets/xwycyj/MVSA-Single)
with the [benchmark label file](https://github.com/cleopatra-itn/fair_multimodal_sentiment).
it keeps equal labels, uses the polar label when the other is neutral, and drops opposing polar labels.
the split groups repeated photos and normalized captions before assigning train, validation, and test folds.

the demo uses the [CLIP ONNX encoders](https://huggingface.co/Xenova/clip-vit-base-patch32) and
[CardiffNLP RoBERTa ONNX](https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest).
the export expects two unit-length 512-component CLIP vectors and the three RoBERTa sentiment logits,
in negative, neutral, positive order. the four outputs are the calibrated caption scores,
calibrated photo scores, blended scores, and the share assigned to the caption.

use `uv run python -m mms.browser` after exporting the head to check how the browser's int8
encoders change the held-out predictions. it uses Python preprocessing and writes
`results/browser.json`. pass `--models` if you already downloaded the three ONNX encoder files.
