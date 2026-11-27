from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import Region, suppress

models = {
    "detection": ("microsoft/table-transformer-detection", 800, ("table", "table rotated")),
    "structure": (
        "microsoft/table-transformer-structure-recognition",
        1000,
        (
            "table",
            "table column",
            "table row",
            "table column header",
            "table projected row header",
            "table spanning cell",
        ),
    ),
}


def pixels(im, limit):
    w, h = im.size
    scale = limit / max(w, h)
    img = im.convert("RGB").resize(
        (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR
    )
    x = np.array(img, dtype=np.float32) / 255
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def decode(logits, boxes, size, labels, threshold):
    w, h = size
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    ids = probs[:, :-1].argmax(axis=-1)
    regions = []
    for p, idx, (cx, cy, bw, bh) in zip(probs, ids, boxes, strict=True):
        if p[idx] < threshold:
            continue
        x1, y1, x2, y2 = np.clip((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), 0, 1)
        regions.append(
            Region((float(x1 * w), float(y1 * h), float(x2 * w), float(y2 * h)), labels[idx], float(p[idx]))
        )
    return regions


class Transformer:
    def __init__(self, kind, backend="onnx", root=Path("data/models"), precision="int8"):
        model_id, self.limit, self.labels = models[kind]
        self.kind = kind
        self.backend = backend
        if backend == "onnx":
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            filename = "model_quantized.onnx" if precision == "int8" else "model.onnx"
            path = root / kind / filename
            if not path.is_file():
                path = hf_hub_download(model_id.replace("microsoft/", "Xenova/"), f"onnx/{filename}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 3
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        else:
            import torch
            from transformers import TableTransformerForObjectDetection

            self.torch = torch
            local = root / kind
            reference = str(local) if (local / "model.safetensors").is_file() else model_id
            self.model = (
                TableTransformerForObjectDetection.from_pretrained(reference, use_pretrained_backbone=False)
                .eval()
                .to(backend)
            )

    def raw(self, im):
        x = pixels(im, self.limit)
        if self.backend == "onnx":
            feed = {"pixel_values": x}
            for inp in self.session.get_inputs():
                if inp.name == "pixel_mask":
                    dtype = np.int64 if inp.type == "tensor(int64)" else np.bool_
                    feed[inp.name] = np.ones((1, *x.shape[-2:]), dtype=dtype)
            logits, boxes = self.session.run(["logits", "pred_boxes"], feed)
            return logits[0], boxes[0]
        with self.torch.inference_mode():
            out = self.model(self.torch.from_numpy(x).to(self.backend))
        return out.logits[0].cpu().numpy(), out.pred_boxes[0].cpu().numpy()

    def __call__(self, im, threshold):
        regions = decode(*self.raw(im), im.size, self.labels, threshold)
        return suppress(regions, 0.65) if self.kind == "detection" else regions
