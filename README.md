# nlp & cv lab

lab tasks for the nlp and computer vision course. everything is pytorch + hugging face, and each trained
model is exported to onnx so it runs directly in the browser on the demo site.

**live demos:** https://nlp-cv-lab.vercel.app

| # | task | status | report | demo |
|---|------|--------|--------|------|
| 01 | image caption generation | live | [pdf](projects/01-image-captioning/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/image-captioning) |
| 02 | seq2seq translation | live | [pdf](projects/02-translation/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/translation) |
| 03 | text summarization | live | [pdf](projects/03-summarization/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/summarization) |
| 04 | question answering | live | [pdf](projects/04-question-answering/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/question-answering) |
| 05 | grammar error correction | live | [pdf](projects/05-grammar-correction/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/grammar-correction) |
| 06 | text emotion classification | live | [pdf](projects/06-emotion-classification/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/emotion-classification) |
| 07 | bilateral image denoising | live | [pdf](projects/07-bilateral-denoising/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/bilateral-denoising) |
| 08 | eye detection & facial landmarks | live | [pdf](projects/08-facial-landmarks/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/facial-landmarks) |
| 09 | human activity recognition | live | [pdf](projects/09-activity-recognition/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/activity-recognition) |
| 10 | vehicle detection & counting | live | [pdf](projects/10-vehicle-counting/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/vehicle-counting) |
| 11 | visual question answering | live | [pdf](projects/11-vqa/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/vqa) |
| 12 | table detection & extraction | live | [pdf](projects/12-table-extraction/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/table-extraction) |
| 13 | signboard text recognition & translation | live | [pdf](projects/13-signboard-ocr/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/signboard-ocr) |
| 14 | product recognition & description | live | [pdf](projects/14-product-recognition/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/product-recognition) |
| 15 | multimodal sentiment analysis | live | [pdf](projects/15-multimodal-sentiment/report/report.pdf) | [demo](https://nlp-cv-lab.vercel.app/p/multimodal-sentiment) |

## layout

```
packages/labcore/   shared helpers (seeding, timing, json results, onnx parity check)
projects/NN-name/   one folder per task: code, configs, tests, results, report
web/                next.js site, one page per task under /p/<slug>
```

each project has its own `pyproject.toml` and venv (managed with uv), so dependencies don't clash between
tasks. trained weights are pushed to the hugging face hub instead of git.

## running a project

```sh
cd projects/07-bilateral-denoising
uv sync
uv run python -m <pkg>.train --help
```

## site

```sh
cd web
pnpm i
pnpm dev
```
