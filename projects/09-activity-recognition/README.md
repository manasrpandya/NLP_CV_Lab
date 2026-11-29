# 09 · human activity recognition

recognise one of eight actions from a short clip. we compare a frame classifier with majority voting,
three clip heads trained over frozen DINOv2 features, zero-shot CLIP and a Kinetics-trained VideoMAE
reference. the browser demo samples frames from a video and shows the predicted action, a timeline and
the effect of leaving out each frame.

- [live demo](https://nlp-cv-lab.vercel.app/p/activity-recognition)
- [report](report/report.pdf)
- [ONNX heads](https://huggingface.co/manasrpandya/har-temporal-onnx)

## data and results

official split 1 of [HMDB51](https://huggingface.co/datasets/CVML-TueAI/HMDB51), restricted to cartwheel, clap,
dive, golf, pullup, pushup, ride bike and shoot ball. we set aside 12 of the official training clips per
class for validation. this gives 464 train, 96 validation and 240 test clips. the single-frame score uses
all 1,920 sampled test frames. the remaining rows score one prediction per clip.

<!-- res -->
| method | unit | top-1 (%) | top-5 (%) |
|---|---|---:|---:|
| single frame | frame | 91.8 | 99.9 |
| frame majority vote | clip | 93.8 | 100.0 |
| mean pool | clip | 95.8 | 100.0 |
| GRU | clip | 92.5 | 100.0 |
| temporal transformer | clip | 94.2 | 100.0 |
| zero-shot CLIP | clip | 90.8 | 100.0 |
| VideoMAE | clip | 96.3 | 99.6 |
| quantised DINOv2 + GRU (ONNX) | clip | 91.7 | 100.0 |
<!-- /res -->

[per-class accuracy, confusion, frame sweep, latency and ONNX parity](results/metrics.json)

## how to run

run from `projects/09-activity-recognition`. use a CUDA runtime for feature extraction and the pretrained
references. the measured runs used a local RTX 2050 while the shared Colab runtime was busy. the small heads train
from cached features on the CPU.

```sh
uv sync
uv run python -m har.data
uv run python -m har.extract
uv run python -m har.train
uv run python -m har.references clip
uv run python -m har.references videomae
uv run python -m har.export
uv run python -m har.results
uv run python -m har.tables
uv run python -m har.figs
(cd report && tectonic report.tex)
uv run pytest -q
```

`bash scripts/colab.sh` runs the same queue in a Colab runtime with `uv` and a logged-in Hugging Face
account. it uploads the feature cache, trained heads, reference results and exports as stages finish,
so a new runtime can resume. set `HAR_RUNS_REPO` to a dataset repo you can write to.

to score the quantised browser encoder with Python ONNX Runtime, run
`uv run python -m har.browser_eval` after export and before generating results.

in the full repository, pass `--site ../../web/lib/activity-recognition/results.json` to `har.results` to
regenerate the demo's results data. the browser uses the published DINOv2-small encoder and downloads
the selected ONNX head from the model repo above.
