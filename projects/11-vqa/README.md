# visual question answering

a question-only prior, a small head on frozen CLIP and three pretrained models on the same images.
the demo runs in the browser, including image uploads, an answer shortlist and image-region maps.

[demo](https://nlp-cv-lab.vercel.app/p/vqa) · [report PDF](report/report.pdf) ·
[ONNX head](https://huggingface.co/manasrpandya/vqa-clip-head-onnx) ·
[checkpoints and predictions](https://huggingface.co/datasets/manasrpandya/vqa-runs)

## results

| method | VQAv2 | yes/no | number | other | VizWiz | rephrase agreement |
|---|---:|---:|---:|---:|---:|---:|
| Question prior | 30.2% | 58.1% | 27.9% | 10.8% | 9.5% | 39.6% |
| CLIP + MLP | 41.9% | 68.3% | 24.1% | 28.1% | 7.6% | 63.3% |
| ViLT | 81.1% | 97.0% | 66.7% | 73.9% | 17.5% | 73.4% |
| BLIP | 84.0% | 98.3% | 72.0% | 77.3% | 18.8% | 77.6% |
| SmolVLM | 27.5% | 27.7% | 28.0% | 27.2% | 8.1% | 51.3% |

official VQA credit on 512 seeded VQAv2 validation questions. the prior and head used 19,431
questions from 3,600 VQAv2 training images. the 400 development images were held out by image.
VizWiz uses 160 examples from its first validation shard. rephrase agreement compares each
of three human variants with the original question across 128 separate image–question groups.
see [summary.json](results/summary.json) for the sizes, timings, confidence intervals, shuffle
ablation and ONNX scores.

adding the image helped overall, especially on the `other` questions. shuffling the test images
dropped CLIP from 41.9% to 30.9%. on VizWiz the head scored 7.6%, below the question prior.
the broad vocabulary and phone-photo reading tasks were a difficult shift for all five models.
the 2.96 MB browser head scored 41.5% with 8-bit CLIP encoders, compared with 34.0% when using
the original head with those encoders.

## reproduce

use Python 3.12 and uv. the relative `packages/labcore` path is included in the project archive.
the data preparation downloads the seeded images and annotations, which use a little over 1 GB.

```sh
uv sync
uv run python -m vqa.data
uv run pytest
```

train the PyTorch head and score the ladder. on the shared machine, run each vision command
with `flock /home/pandya/Downloads/nlp_cv_lab_orch/locks/gpu.lock` before `uv run`.

```sh
uv run python -m vqa.train --features
uv run python -m vqa.train --fit
uv run python -m vqa.evaluate prior
uv run python -m vqa.evaluate clip
uv run python -m vqa.evaluate vilt
uv run python -m vqa.evaluate blip
uv run python -m vqa.evaluate smol --bs 2
uv run python -m vqa.export
```

the browser reuses two split q8 CLIP encoders from Xenova. the quantized training command fits
a head on those exact features. the first ONNX test records what happens when the original
PyTorch head is used with these encoders. the second records the deployed combination.

```sh
CUDA_VISIBLE_DEVICES="" uv run python -m vqa.quantized
mv runs/quantized.json runs/quantized-transfer.json
CUDA_VISIBLE_DEVICES="" uv run python -m vqa.train --out runs/q8 --encoder q8 --bs 16 --splits train dev
uv run python -m vqa.export --run runs/q8 --encoder q8 --dest runs/q8/onnx
CUDA_VISIBLE_DEVICES="" uv run python -m vqa.quantized --exported runs/q8/onnx
uv run python -m vqa.tables
CUDA_VISIBLE_DEVICES="" uv run python -m vqa.figs --browser runs/q8
(cd report && tectonic report.tex)
```

pass `--site ../../web/lib/vqa/results.json` to `vqa.tables` to regenerate the demo chart data.
`scripts/colab.sh` runs the queue on a Colab T4, with completed stages restored from
`VQA_RUNS_REPO` (default `manasrpandya/vqa-runs`). it uses an authenticated Hugging Face session
with write access to the run and model repos. hold the shared Colab lock for the lifetime of
the runtime. the published benchmark used the local RTX 2050 after the Colab session disappeared.

the data sources are [VQAv2](https://visualqa.org/download.html),
[VQA-Rephrasings](https://facebookresearch.github.io/VQA-Rephrasings/), and
[VizWiz validation](https://vizwiz.org/tasks-and-datasets/vqa/).
