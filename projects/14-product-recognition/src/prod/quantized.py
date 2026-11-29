import argparse
import json

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download
from transformers import CLIPImageProcessor

from .data import image, read, root, square
from .models import Probe
from .recognise import accuracy, clip_repo, guesses, targets

repo = "Xenova/clip-vit-base-patch32"
revision = "6b7c523703ae26e39be4b03774966f8571c7f523"


def run(variant):
    torch.set_num_threads(2)
    folds, labels = read()
    sizes = [len(group) for group in labels]
    rows = folds[-1][:128]
    proc = CLIPImageProcessor.from_pretrained(clip_repo)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    mdl = ort.InferenceSession(
        hf_hub_download(repo, f"onnx/vision_model_{variant}.onnx", revision=revision),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    feats = []
    for i in range(0, len(rows), 8):
        x = proc(images=[square(image(r)) for r in rows[i : i + 8]], return_tensors="np").pixel_values
        (y,) = mdl.run(["image_embeds"], {"pixel_values": x})
        feats.append(y / np.linalg.norm(y, axis=1, keepdims=True))
    q = torch.from_numpy(np.concatenate(feats))
    f = torch.load(root / "clip.pt")["feats"][-1][: len(rows)]
    ck = torch.load(root / "probe.pt")
    head = Probe(sizes)
    head.load_state_dict(ck["model"])
    y = targets([rows])[0]
    with torch.inference_mode():
        p, p_q = head(f), head(q)
    out = {
        "variant": variant,
        "n": len(rows),
        "mean_cosine": (q * f).sum(dim=1).mean().item(),
        "field_agreement": (guesses(p, sizes) == guesses(p_q, sizes)).float().mean().item(),
        "source": accuracy(p, y, sizes),
        "onnx": accuracy(p_q, y, sizes),
    }
    (root / f"{variant}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant", choices=("quantized", "q4", "fp16"))
    run(p.parse_args().variant)
