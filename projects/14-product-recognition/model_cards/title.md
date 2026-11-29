---
tags:
- onnx
- text-generation
datasets:
- ashraq/fashion-product-images-small
---

# product title writer

a compact GRU trained on fashion catalogue titles conditioned on five predicted attributes. `title.onnx` predicts one token per call. pass the five int64 label indices as `attrs`, the previous int64 token as `token`, and the float32 GRU state as `state`. on the first call use token 1, a zero state of shape (1, 1, 128), and set the float32 input `first` to 1. pass back `next_state` with `first` set to 0 on later calls. token 2 ends the title.

the raw model can add brand names or contradict predicted labels. the web demo keeps only compatible type, colour and audience words, with a deterministic fallback. the lexicon and vocabulary are in `config.json`.

[demo](https://nlp-cv-lab.vercel.app/p/product-recognition) · [recognition models](https://huggingface.co/manasrpandya/product-vision-onnx)
