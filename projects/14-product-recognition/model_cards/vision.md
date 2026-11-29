---
tags:
- onnx
- image-classification
datasets:
- ashraq/fashion-product-images-small
---

# product recognition

five separate predictions (category, type, colour, audience and use) for fashion catalogue photos.

- `probe.onnx` takes one L2-normalized 512-dimensional CLIP embedding and returns concatenated logits.
- `mobile.onnx` takes one 160 × 160 RGB image in NCHW order. pad the short side to a white square before resizing, scale to [0, 1], and normalize with mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225).
- `config.json` gives the output groups, labels, validation-fitted temperatures and CLIP prompt projections.
- `catalogue.f32` contains 256 normalized embeddings as little-endian float32 rows in demo catalogue order.

the evaluation used 6,000 training, 1,000 validation and 1,000 test products. exact product-type accuracy was 85.2% for the probe and 83.2% for MobileNetV3. the model applies to catalogue-style fashion photos and uses the catalogue's label vocabulary.

[demo](https://nlp-cv-lab.vercel.app/p/product-recognition) · [code](https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/14-product-recognition)
