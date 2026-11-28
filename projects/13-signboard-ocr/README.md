# signboard text recognition & translation

read english and hindi sign photos, find where the words are, and translate the text in place. the browser demo runs PaddleOCR and OPUS-MT locally after downloading the ONNX models. choose a bundled sign or upload your own photo, switch directions, and copy the text you get back.

[live demo](https://nlp-cv-lab.vercel.app/p/signboard-ocr) · [pdf report](report/report.pdf) · [github](https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/13-signboard-ocr)

## results

OCR is evaluated on the 500-image ICDAR 2015 incidental text test set and the 16-image Hindi split of the full-image IndicSTR12 mirror. the six OCR scores below are percentages. crop accuracy and CER give each reader the annotated quadrilaterals. full photo accuracy requires both an overlapping box and the right word. latency is warm CPU time per image. the second table is corpus chrF on ten checked sign phrases in each direction. lowercasing long all-capital words lifts english-to-hindi chrF from 20.7 to 25.8 on the same PaddleOCR reads.

<!-- results table -->

| set | reader | precision | recall | h-mean | crop accuracy | CER | full photo accuracy | median ms | p90 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| english | Tesseract (default) | 16.9 | 3.9 | 6.4 | 12.4 | 51.7 | 2.9 | 178 | 210 |
| english | Tesseract (sparse) | 3.3 | 16.9 | 5.5 | 12.4 | 51.7 | 7.5 | 404 | 680 |
| english | PaddleOCR | 57.0 | 64.4 | 60.4 | 78.2 | 7.9 | 48.8 | 191 | 264 |
| hindi | Tesseract (default) | 32.6 | 17.1 | 22.5 | 16.6 | 69.5 | 12.2 | 75 | 291 |
| hindi | Tesseract (sparse) | 9.9 | 25.4 | 14.2 | 16.6 | 69.5 | 16.0 | 324 | 930 |
| hindi | PaddleOCR | 61.3 | 81.2 | 69.8 | 65.2 | 17.2 | 48.6 | 122 | 252 |

| direction | checked transcript | PaddleOCR | Tesseract (default) | Tesseract (sparse) |
|---|---:|---:|---:|---:|
| english to hindi | 28.2 | 25.8 | 0.0 | 1.8 |
| hindi to english | 26.7 | 23.8 | 0.0 | 7.2 |

<!-- results table -->

the annotated Hindi boxes cover the target script. extra English text on bilingual signs can count against precision. the benchmark includes two Tesseract modes so the comparison also tests its sparse-text setting. see [per-image predictions and checked references](results/) for individual errors and region coordinates.

## run it

install Python 3.12, uv, Tesseract on your path and, to regenerate figures, fontconfig, a Noto Sans Devanagari font and Pillow RAQM support. the project loads test data and weights from pinned Hugging Face revisions. the zip preserves the relative path to the shared `labcore` package.

```sh
uv sync
uv run python -m sign.assets
OMP_THREAD_LIMIT=1 uv run python -m sign.eval
uv run python -m sign.translate
uv run python -m sign.figs
uv run python -m sign.tables --readme README.md
(cd report && tectonic report.tex)
uv run pytest -q
```

one photo from the command line, with the recognised words, coordinates and an optional box overlay.

```sh
uv run python -m sign.read /path/to/sign.jpg --lang hi --translate --overlay /tmp/boxes.jpg
```

for the web copy, run `uv run python -m sign.site` and `uv run python -m sign.tables --web ../../web/lib/signboard-ocr/results.json` from this folder. then run `pnpm install --frozen-lockfile && pnpm dev` in `web/` and open `/p/signboard-ocr`. use `?ep=wasm` to force CPU inference.

## data and model files

- ICDAR 2015 [challenge paper](https://rrc.cvc.uab.es/files/Robust-Reading-Competition-Karatzas.pdf) and [test archives](https://huggingface.co/datasets/dlxjj/ICDAR2015).
- IndicSTR12 [dataset paper](https://arxiv.org/abs/2403.08007) and [full-image mirror](https://huggingface.co/datasets/darknight054/indicstr12-full).
- PaddleOCR [text detector](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx), [english reader](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx) and [devanagari reader](https://huggingface.co/PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx).
- OPUS-MT [english to hindi ONNX](https://huggingface.co/Xenova/opus-mt-en-hi) and [hindi to english ONNX](https://huggingface.co/Xenova/opus-mt-hi-en).
