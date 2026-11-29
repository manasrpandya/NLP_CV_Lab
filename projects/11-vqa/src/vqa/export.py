import argparse
from pathlib import Path

import torch
from huggingface_hub import HfApi
from labcore import dump, parity

from .evaluate import load_head

hub_repo = "manasrpandya/vqa-clip-head-onnx"


def export(run, dest, upload, encoder):
    torch.set_num_threads(4)
    head, labels = load_head(run, "cpu")
    dest.mkdir(parents=True, exist_ok=True)
    mdl = dest / "head.onnx"
    gen = torch.Generator().manual_seed(11)
    x, q = [torch.randn(4, 512, generator=gen) for _ in range(2)]
    torch.onnx.export(
        head,
        (x, q),
        str(mdl),
        input_names=["image", "text"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "text": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    with torch.inference_mode():
        ref = head(x, q).numpy()
    ok, errors = parity([ref], mdl, {"image": x.numpy(), "text": q.numpy()}, atol=1e-4)
    if not ok:
        raise ValueError(f"ONNX logit error: {errors}")
    dump(labels, dest / "labels.json")
    dump(
        {
            "bytes": mdl.stat().st_size,
            "max_logit_error": errors[0],
            "opset": 17,
            "encoder": encoder,
            "inputs": {"image": [None, 512], "text": [None, 512]},
        },
        dest / "export.json",
    )
    (dest / "README.md").write_text(f"""---
library_name: onnx
tags:
- visual-question-answering
---

# clip vqa head

this is a small MLP trained on a fixed sample of VQAv2 train. it takes two projected float32
embeddings from CLIP ViT-B/32, one per image and one per question, each shaped batch × 512.
it returns temperature-scaled logits in the order of `labels.json`. apply softmax over answers
to get scores over this vocabulary. the scores do not account for answers outside the vocabulary.

training encoder: `{encoder}`. when using the q8 head, pair it with the split
`vision_model_quantized.onnx` and `text_model_quantized.onnx` encoders from
[Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32).
training, evaluation and export code live in the
[lab project](https://github.com/manasrpandya/NLP_CV_Lab/tree/main/projects/11-vqa).
""")
    if upload:
        api = HfApi()
        api.create_repo(hub_repo, exist_ok=True)
        print(api.upload_folder(repo_id=hub_repo, folder_path=dest, commit_message="upload clip vqa head"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs"))
    p.add_argument("--dest", type=Path, default=Path("runs/onnx"))
    p.add_argument("--upload", action="store_true")
    p.add_argument("--encoder", choices=("pytorch", "q8"), default="pytorch")
    args = p.parse_args()
    export(args.run, args.dest, args.upload, args.encoder)


if __name__ == "__main__":
    main()
