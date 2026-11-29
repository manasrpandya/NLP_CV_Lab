import argparse
from pathlib import Path

from huggingface_hub import HfApi
from labcore import dump, load

from har.constants import dim, labels, nframes
from har.export import model_repo
from har.models import deployable

card = """---
library_name: onnx
pipeline_tag: video-classification
datasets:
- CVML-TueAI/HMDB51
base_model:
- facebook/dinov2-small
tags:
- action-recognition
- temporal-model
---

# HMDB51 temporal heads

Three temporal classification heads trained on eight classes from HMDB51 official split 1.
These graphs take frame embeddings as input. Use the CLS token from the final hidden
state of [DINOv2-small](https://huggingface.co/onnx-community/dinov2-small) on RGB frames.

| graph | input | output |
|---|---|---|
| mean.onnx | features, float32 [batch, frames, 384] | logits, float32 [batch, 8] |
| gru.onnx | features, float32 [batch, frames, 384] | logits, float32 [batch, 8] |
| transformer.onnx | features, float32 [batch, frames, 384] | logits, float32 [batch, 8] |

Both axes accept variable lengths, with 1 to 8 frames supported. For a full clip,
sample 8 evenly spaced midpoints in time. Keep frame order for the GRU and transformer.
The scores are uncalibrated and cover only the following actions, in order:

`cartwheel`, `clap`, `dive`, `golf`, `pullup`, `pushup`, `ride_bike`, `shoot_ball`.

`metrics.json` has test results and `parity.json` records comparison with PyTorch across
all supported frame counts on every held-out clip. The checkpoints do not detect the
start and end of actions, and have no unknown-action class.

- [browser demo](https://nlp-cv-lab.vercel.app/p/activity-recognition)
- [code and report](https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/09-activity-recognition)
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=Path, default=Path("runs/onnx"))
    p.add_argument("--metrics", type=Path, default=Path("results/metrics.json"))
    p.add_argument("--repo", default=model_repo)
    args = p.parse_args()
    info = load(args.metrics)
    dump(info, args.onnx / "metrics.json")
    dump(
        {"labels": labels, "frames": nframes, "feature_size": dim, "recommended": info["best"]},
        args.onnx / "config.json",
    )
    (args.onnx / "README.md").write_text(card)
    files = [f"{k}.onnx" for k in deployable] + ["config.json", "README.md", "metrics.json", "parity.json"]
    for f in files:
        if not (args.onnx / f).is_file():
            raise FileNotFoundError(args.onnx / f)
    api = HfApi()
    api.create_repo(args.repo, exist_ok=True)
    print(api.upload_folder(repo_id=args.repo, folder_path=args.onnx, allow_patterns=files))


if __name__ == "__main__":
    main()
