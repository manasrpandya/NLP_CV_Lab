# image caption generation

a CNN and attention LSTM trained from scratch, and a frozen ViT-tiny with a four-layer GPT-2 decoder trained on Flickr8k. the second model runs in the browser. tap a generated word to see which patches the decoder attended to, or try the creative setting to get a different caption.

[demo](https://nlp-cv-lab.vercel.app/p/image-captioning) · [report](report/report.pdf) · [ONNX model](https://huggingface.co/manasrpandya/flickr-cap-onnx) · [training weights](https://huggingface.co/manasrpandya/flickr-caption-runs)

## results

160 held-out Flickr8k photos, with five references each.

| model | decoding | CIDEr | BLEU-4 | METEOR | CLIPScore |
| --- | --- | --- | --- | --- | --- |
| CNN + LSTM | greedy | 0.147 | 0.077 | 0.126 | 0.472 |
| ViT + GPT-2 | greedy | 0.368 | 0.131 | 0.178 | 0.649 |
| ViT + GPT-2 | beam | 0.420 | 0.156 | 0.182 | 0.647 |
| ViT + GPT-2 | nucleus | 0.253 | 0.077 | 0.154 | 0.631 |
| BLIP-base | greedy | 0.660 | 0.242 | 0.208 | 0.732 |
| GIT-base | greedy | 0.573 | 0.226 | 0.177 | 0.716 |
| ViT-GPT2-COCO | greedy | 0.544 | 0.173 | 0.209 | 0.718 |

beam search improves overlap with the reference captions. nucleus sampling uses 291 word types, up from 151 with greedy decoding, while CIDEr drops from 0.368 to 0.253. the [report](report/report.pdf) has the diversity, latency and Flickr30k tables.

## data and training

run these from the project directory with python 3.12 and uv. for a cpu install, use `uv pip install --torch-backend=cpu -e .` inside a virtual environment. evaluation also needs `java` on PATH for METEOR and the PTB tokenizer.

```sh
uv sync
uv run python -m cap.data --sample 1000 128 160 --seed 42
uv run python -m cap.train cnn --data data/flickr8k-sample --out runs/cnn --epochs 12
uv run python -m cap.train vit --data data/flickr8k-sample --out runs/vit --epochs 14
```

`cap.data` without `--sample` prepares the complete 6,000/1,000/1,000 image Karpathy split. omit `--data data/flickr8k-sample` to train on that split. dataset preparation uses the [Flickr8k image mirror](https://huggingface.co/datasets/intro/flickr8k) and the [Karpathy annotations](https://cs.stanford.edu/people/karpathy/deepimagesent/). training uses five caption targets per image and keeps the checkpoint with the lowest validation loss. `scripts/colab.sh` runs the full split queue and saves each completed run to the hub.

## evaluation

```sh
uv run bash scripts/eval.sh data/flickr8k-sample
uv run python -m cap.data --name flickr30k
uv run bash scripts/eval.sh data/flickr30k
```

the queue evaluates the two trained models and the pretrained BLIP-base, GIT-base and ViT-GPT2-COCO references. it tries greedy, beam and nucleus decoding on the ViT + GPT-2 captioner. the Flickr30k images come from the [CLIP Benchmark test shards](https://huggingface.co/datasets/clip-benchmark/wds_flickr30k) and are matched to the Karpathy test references. excluding image IDs present anywhere in Flickr8k leaves 761 transfer images. use `--flickr30k-shards 1` with `cap.data` for the first 200 images.

evaluation saves BLEU-1 through BLEU-4, METEOR, ROUGE-L, CIDEr, CLIPScore, vocabulary size, distinct-1/2, and warm inference latency. `--clip` uses the original float32 CLIP model. `--clip-graph` accepts a local [ViT-B/32 ONNX conversion](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/main/onnx) and records its precision in the result JSON.

## export and report

```sh
uv run python -m cap.export runs/vit --out runs/onnx
uv run python -m cap.tables --site ../../web/lib/image-captioning/results.json
uv run python -m cap.figs --data data/flickr8k-sample --details runs/details/vit.json
(cd report && tectonic report.tex)
uv run pytest
```

the export contains the processor, tokenizer, encoder graph and decoder graph in Transformers.js layout. the decoder returns one map per generated position. the export checks matched maximum-logit tokens and numerical differences on three batches before publishing. add `--repo manasrpandya/flickr-cap-onnx` to publish with the logged-in Hugging Face CLI.
