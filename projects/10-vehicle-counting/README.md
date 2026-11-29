# vehicle detection and counting

draw a line across a traffic clip and count the cars, buses, trucks and vans that cross it.
the two RT-DETR modes in the demo run in a worker and keep uploaded videos on the device.

[demo](https://nlp-cv-lab.vercel.app/p/vehicle-counting) · [report](report/report.pdf) ·
[ONNX model](https://huggingface.co/manasrpandya/traffic-det-onnx)

## results

1241 training frames, 470 validation frames and 400 scored test frames from disjoint UA-DETRAC
sequences. the reference counts use the original 25 fps track IDs across four 16-second windows.
detections and tracks are evaluated every fourth frame.

| detector | mAP50 | mAP50:95 | count MAE | count MAPE | id switches |
|---|---:|---:|---:|---:|---:|
| mog2 + blobs | 0.005 | 0.002 | 3.00 | 26.7% | 40 |
| coco rt-detr | 0.430 | 0.241 | 5.00 | 33.3% | 396 |
| traffic rt-detr | 0.460 | 0.323 | 1.00 | 6.7% | 58 |

fine-tuning improved the total count error and cut ID switches relative to the COCO detector.
the class results are uneven. car and bus AP increased, truck-proxy AP fell, and van AP stayed zero.
truck here uses the broader UA-DETRAC `others` annotation, which includes trucks and tankers.
the COCO model has no van label. an exact total can still contain class or direction mistakes,
as seen in MVI 40701. the per-class AP, crossing events and per-clip errors are in
[results/eval.json](results/eval.json).

## reproduce

use Python 3.12 and uv. run these commands from this folder inside the repository.
the editable `labcore` dependency lives at `../../packages/labcore`. preserve that relative path
if you archive the project and its shared dependency.

```sh
uv sync
uv run python -m veh.data
uv run python -m veh.train
uv run python -m veh.evaluate
uv run python -m veh.export
uv run python -m veh.tables
uv run python -m veh.figs
(cd report && tectonic report.tex)
uv run pytest -q
```

the default training schedule is five epochs with batch size four. the best checkpoint by
validation loss is written to `runs/best.pt`. the export checks both tensors against PyTorch
on eight real frames before saving parity and latency results to `results/onnx.json`.
use `python -m veh.clips` with ffmpeg installed to regenerate the bundled samples, and pass
`--web ../../web/lib/vehicle-counting/results.json` to `veh.tables` to refresh the website results.

## sources

- [UA-DETRAC benchmark](https://arxiv.org/abs/1511.04136), Wen et al. sample clips and example frames
  use the [Hugging Face mirror](https://huggingface.co/datasets/kalyan1729/trafficmanagementdataset),
  marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). demo clips were trimmed and resized.
- [PekingU/rtdetr_r18vd](https://huggingface.co/PekingU/rtdetr_r18vd), Apache 2.0. the
  general-purpose demo uses the [ONNX Community quantized export](https://huggingface.co/onnx-community/rtdetr_r18vd).
- [SORT](https://arxiv.org/abs/1602.00763) and [ByteTrack](https://arxiv.org/abs/2110.06864)
  informed the box prediction and two-pass score matching.
