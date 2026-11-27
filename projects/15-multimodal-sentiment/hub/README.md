---
tags:
- onnx
- sentiment-analysis
- image-text
base_model:
- openai/clip-vit-base-patch32
- cardiffnlp/twitter-roberta-base-sentiment-latest
---

# mvsa fusion head

a small per-post gate and two linear classifiers trained on MVSA-Single. the encoders are frozen
and are available separately from Xenova as `clip-vit-base-patch32` and
`twitter-roberta-base-sentiment-latest`.

| input | shape | features |
|---|---|---|
| `caption` | batch × 512 | unit-normalized projected CLIP text embedding |
| `image` | batch × 512 | unit-normalized projected CLIP vision embedding |
| `tweet` | batch × 3 | CardiffNLP RoBERTa logits in negative, neutral, positive order |

all inputs are float32. `text`, `visual`, and `fused` are raw scores in the same class
order. use softmax if probabilities are needed. `text_weight` has shape batch × 1.
`fused = text_weight * text + (1 - text_weight) * visual`.

the [lab repository](https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/15-multimodal-sentiment)
has the training code, split and preprocessing details, test results, and the report.
[try the browser demo](https://nlp-cv-lab.vercel.app/p/multimodal-sentiment).

the head was trained on English social media posts with pooled weak labels. it sometimes flips a correct
caption prediction and has limited coverage of literal positive/negative conflicts because these were
excluded when the benchmark labels were pooled.

on the 451-post grouped test split, the gated model scored 0.721 accuracy and 0.655 macro-F1.
equal late fusion scored 0.666 macro-F1 and matched early fusion scored 0.685.
with the int8 browser encoder graphs and Python preprocessing, the gate scored 0.654 macro-F1
and agreed with the original encoders' gated label on 88.2% of posts.
