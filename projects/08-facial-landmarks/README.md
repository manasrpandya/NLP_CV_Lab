# eye detection & facial landmarks

a Haar cascade for eye boxes, a ResNet-18 heatmap model trained on WFLW for 98 face points, and a
pretrained PIPNet reference. the browser starts with UltraFace, then lets you switch between the eye
cascade and the landmark model, inspect one face up close and see the predicted eye state.

[demo](https://nlp-cv-lab.vercel.app/p/facial-landmarks) · [report](report/report.pdf) ·
[ONNX model](https://huggingface.co/manasrpandya/face-landmarks-onnx)

## results

all 2,500 WFLW test faces use the same square crop derived from the annotation box. NME divides the
mean point error by the distance between the outer eye corners. failure is NME above 0.10 and the
cumulative-error AUC is normalised over 0–0.10. the Haar cascade produces rectangles, so it is scored
with eye-box overlap.

<!-- results -->

| method | NME ↓ | failure ↓ | AUC ↑ |
|---|---:|---:|---:|
| mean shape | 26.88% | 83.88% | 3.39% |
| heatmap network | 5.68% | 9.04% | 47.61% |
| PIPNet reference | 6.40% | 11.84% | 43.39% |

Haar found 36.14% of annotated eyes. eye boxes made from the heatmap net's predicted contours found 95.74%. on the CEW holdout, the eye-state rule scored 84.38% balanced accuracy on the supplied crops.

<!-- /results -->

[subset scores](results/wflw.json) · [photo-level detector check](results/detector.json) ·
[CEW](results/cew.json) · [ONNX parity and timing](results/onnx.json) ·
[training history](results/train.json) · [photo-disjoint run](results/disjoint.json)

## reproduce

run these from `projects/08-facial-landmarks`. the downloads use around 4 GB before cached crops.
`bsdtar` is used to unpack the original CEW authors’ archive.

```sh
uv sync
uv run python -m lmk.data
uv run python -m lmk.data --cew
uv run python -m lmk.train
uv run python -m lmk.export
cp ckpt/train.json results/train.json
uv run python -m lmk.evaluate
uv run python -m lmk.train --disjoint --out ckpt/disjoint
uv run python -m lmk.disjoint
uv run python -m lmk.figs
uv run python -m lmk.tables
(cd report && tectonic report.tex)
uv run pytest -q
```

the image source is [WIDER Face on Hugging Face](https://huggingface.co/datasets/CUHK-CSE/wider_face).
the [MMPose WFLW annotation archive](https://download.openmmlab.com/mmpose/datasets/wflw_annotations.tar)
provides the split, boxes, landmarks and subset membership. an axis of the box is replaced by the
label extent when it is inverted or excludes annotated landmarks. this restores boxes clipped at the
wrong height in some portrait images. the cached arrays keep the face coordinates and the repair flag
for every row. add `--rebuild` to `lmk.data` after changing the crop code.

the PIPNet and UltraFace graphs are from [SeasonEngine/Vision](https://huggingface.co/SeasonEngine/Vision).
the train run keeps its best weights and an epoch checkpoint. use `--resume` with the same schedule and
output folder to continue an interrupted run. the photo-disjoint evaluation reads the main run's predictions so
its errors can be compared on the same groups of test faces.

inside the full repository, `python -m lmk.tables --site` also refreshes the site’s result data and
`python -m lmk.cascade` converts the OpenCV cascade XML to the browser file. the sample photos are
[STS-93 astronaut Eileen Collins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)
and [the Apollo 11 crew](https://www.nasa.gov/mission/apollo-11/), both from NASA.
