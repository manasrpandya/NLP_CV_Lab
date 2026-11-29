from itertools import islice

import torch
from torch import nn
from torch.nn import functional as f
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

from .data import open_image

clip_repo = "openai/clip-vit-base-patch32"
clip_rev = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def batches(items, bs):
    it = iter(items)
    while batch := list(islice(it, bs)):
        yield batch


class Encoder:
    def __init__(self, dev):
        args = {"revision": clip_rev}
        self.mdl = CLIPModel.from_pretrained(clip_repo, **args).eval().to(dev)
        self.proc = CLIPImageProcessor.from_pretrained(clip_repo, **args)
        self.tok = CLIPTokenizerFast.from_pretrained(clip_repo, **args)
        self.dev = dev

    def pixels(self, ims):
        return self.proc(ims, return_tensors="pt")["pixel_values"].to(self.dev)

    @torch.inference_mode()
    def vision(self, x):
        out = self.mdl.vision_model(pixel_values=x)
        return self.mdl.visual_projection(out.pooler_output)

    @torch.inference_mode()
    def text(self, questions):
        x = self.tok(questions, padding=True, truncation=True, max_length=77, return_tensors="pt")
        out = self.mdl.text_model(**x.to(self.dev))
        return self.mdl.text_projection(out.pooler_output)


@torch.inference_mode()
def encode(enc, root, rows, bs, show=lambda x, **_: x):
    images = list(dict.fromkeys(r["image"] for r in rows))
    index = {im: i for i, im in enumerate(images)}
    xx = []
    for group in show(batches(images, bs), total=(len(images) + bs - 1) // bs, desc="images"):
        x = enc.pixels([open_image(root, {"image": im}) for im in group])
        xx.append(enc.vision(x).cpu())
    qs = []
    for group in show(batches(rows, bs), total=(len(rows) + bs - 1) // bs, desc="questions"):
        qs.append(enc.text([r["question"] for r in group]).cpu())
    return torch.cat(xx)[[index[r["image"]] for r in rows]], torch.cat(qs)


class Head(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1536, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(384, k),
        )
        self.register_buffer("temperature", torch.ones(()))

    def forward(self, image, text):
        image = f.normalize(image) * 512**0.5
        text = f.normalize(text) * 512**0.5
        return self.layers(torch.cat([image, text, image * text], dim=-1)) / self.temperature


@torch.inference_mode()
def occlusion(enc, head, im, question, side=3):
    px = enc.pixels([im])
    x = px.repeat(1 + side * side, 1, 1, 1)
    height, width = px.shape[-2:]
    for i in range(side * side):
        row, col = divmod(i, side)
        x[
            i + 1,
            :,
            row * height // side : (row + 1) * height // side,
            col * width // side : (col + 1) * width // side,
        ] = 0
    image = enc.vision(x)
    text = enc.text([question]).expand(len(x), -1)
    logits = head(image, text)
    idx = logits[0].argmax().item()
    heat = (logits[0, idx] - logits[1:, idx]).clamp_min(0).reshape(side, side)
    return idx, heat.cpu().numpy()


def grad_cam(enc, head, im, question):
    px = enc.pixels([im])
    q = enc.text([question]).clone()
    activations = []
    layer = enc.mdl.vision_model.encoder.layers[-1].layer_norm1
    hook = layer.register_forward_hook(lambda _, __, value: activations.append(value))
    try:
        with torch.enable_grad():
            x = enc.mdl.vision_model(pixel_values=px).pooler_output
            logits = head(enc.mdl.visual_projection(x), q)
            idx = logits[0].argmax().item()
            (grad,) = torch.autograd.grad(logits[0, idx], activations[0])
    finally:
        hook.remove()
    weights = grad[0, 1:].mean(dim=0)
    heat = (activations[0][0, 1:].detach() @ weights).clamp_min(0)
    return idx, heat.reshape(7, 7).cpu().numpy()
