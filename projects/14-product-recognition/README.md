# task 14 · product recognition and description

[try the demo](https://nlp-cv-lab.vercel.app/p/product-recognition) · [report](report/report.pdf) · [vision ONNX](https://huggingface.co/manasrpandya/product-vision-onnx) · [title ONNX](https://huggingface.co/manasrpandya/product-title-onnx)

pick a fashion photo, identify five catalogue attributes, find similar products and write a title. the browser uses a learned title draft, keeps compatible label words, and offers plain and marketing descriptions from the predicted attributes.

## results

6,000 train, 1,000 validation and 1,000 test images from [fashion product images (small)](https://huggingface.co/datasets/ashraq/fashion-product-images-small). identical normalized titles share a split. top-1 / top-5 accuracy in percent:

| method | category | type | colour | audience | use |
|---|---:|---:|---:|---:|---:|
| zero-shot CLIP | 95.7 / 100 | 60.3 / 91.9 | 36.7 / 82.6 | 57.1 / 100 | 72.5 / 100 |
| CLIP linear probe | 99.9 / 100 | 85.2 / 99.5 | 67.8 / 92.8 | 87.3 / 100 | 91.8 / 100 |
| fine-tuned MobileNetV3 Small | 99.6 / 100 | 83.2 / 98.4 | 66.8 / 92.9 | 88.7 / 100 | 90.4 / 100 |

top-5 is automatic for fields with at most five classes. for retrieval, an image is relevant when both type and base colour match the query. against the full training gallery, recall@4 was 5.2% and hit@4 was 63.2% over 962 eligible test queries. on the 256-item browser gallery, recall@4 was 49.7% and hit@4 was 60.8% over 520 eligible queries. full numbers are in [metrics.json](results/metrics.json).

| text method | BLEU | CIDEr | contradiction | attribute coverage |
|---|---:|---:|---:|---:|
| label template | 7.47 | 1.06 | 0.0% | 100.0% |
| raw GRU | 13.18 | 1.47 | 13.1% | 92.1% |
| BLIP base | 0.32 | 0.24 | 76.0% | 36.5% |
| filtered GRU (demo) | 7.56 | 1.52 | 0.0% | 100.0% |

the contradiction check compares recognized type, colour and audience words with the probe's predictions. the [20-photo review](results/audit.json) includes examples of wrong brands, ambiguous colours and plausible captions with wording different from the catalogue. the filtered title inherits errors in the predicted labels.

## run

from the repository root, enter the project directory. the project uses python 3.12 and the shared package at packages/labcore.

```sh
cd projects/14-product-recognition
uv sync
uv run ruff check .
uv run pytest -q
```

run the resumable Colab T4 queue with scripts/colab.sh. it uses an authenticated colab CLI and Hugging Face CLI. finished stages are downloaded into runs/ and saved to the run cache. the PRODUCT_COLAB_LOCK and PRODUCT_RUNS_REPO environment variables can override the shared lock and run-cache paths. train locally with the same stages as follows, using the shared GPU lock on the lab machine.

```sh
uv run python -m prod.recognise clip
uv run python -m prod.recognise probe
uv run python -m prod.recognise mobile
uv run python -m prod.language title
uv run python -m prod.language reference
uv run python -m prod.export
uv run python -m prod.figs
(cd report && tectonic report.tex)
```

the export writes ONNX files under runs/, browser assets under ../../web/public/product-recognition and measured values into results/. use prod.export --push from the publishing account to update the Hub models. the production worker pins revisions, so update the worker when publishing new weights or a new catalogue. compare browser encoder variants with uv run python -m prod.quantized q4 (or fp16 or quantized). the measured comparison is in [browser-encoder.json](results/browser-encoder.json).

from web/, run pnpm install --frozen-lockfile then pnpm dev and visit /p/product-recognition. append ?ep=wasm to force the CPU backend. the largest first download is the pretrained CLIP image encoder (about 64 MB on WASM). the small MobileNet classifier still uses CLIP for the separate similar-photo search.

catalogue photos and titles are credited to [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small).
