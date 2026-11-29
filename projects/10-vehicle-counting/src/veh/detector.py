import cv2
import numpy as np

from veh.data import classes

base_model = "PekingU/rtdetr_r18vd"
base_revision = "ac77a11ff0170a41b771c03264987f8ce2b0d753"
side = 320
score_floor = 0.005
track_score = 0.30


def pixels(im):
    rgb = cv2.cvtColor(cv2.resize(im, (side, side), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255


def model(pretrained=True):
    from transformers import RTDetrForObjectDetection

    mdl = RTDetrForObjectDetection.from_pretrained(
        base_model, revision=base_revision, disable_custom_kernels=True
    )
    if not pretrained:
        # start the four rows from their closest COCO categories
        import torch
        from torch import nn

        rows = [2, 5, 7, 2]

        def subset(head):
            new = nn.Linear(head.in_features, len(rows))
            with torch.no_grad():
                new.weight.copy_(head.weight[rows])
                new.bias.copy_(head.bias[rows])
                new.bias[-1] -= 2
            return new

        mdl.model.enc_score_head = subset(mdl.model.enc_score_head)
        heads = nn.ModuleList(subset(head) for head in mdl.class_embed)
        mdl.class_embed = heads
        mdl.model.decoder.class_embed = heads
        emb = mdl.model.denoising_class_embed.weight
        mdl.model.denoising_class_embed = nn.Embedding.from_pretrained(
            emb.detach()[rows + [len(emb) - 1]].clone(), freeze=False, padding_idx=len(rows)
        )
        mdl.config.id2label = dict(enumerate(classes))
        mdl.config.label2id = {name: i for i, name in enumerate(classes)}
    return mdl


def decode(logits, boxes, pretrained=False):
    if pretrained:
        logits = logits[:, [2, 5, 7]]
    cats = logits.argmax(axis=1)
    scores = 1 / (1 + np.exp(-np.clip(logits.max(axis=1), -80, 80)))
    xy = boxes[:, :2]
    wh = boxes[:, 2:] / 2
    coords = np.clip(np.concatenate([xy - wh, xy + wh], axis=1), 0, 1)
    order = np.argsort(-scores, kind="stable")[:100]
    detections = []
    for i in order:
        x1, y1, x2, y2 = coords[i]
        if scores[i] < score_floor:
            break
        if x2 > x1 and y2 > y1:
            detections.append(
                {
                    "box": coords[i].tolist(),
                    "cls": int(cats[i]),
                    "score": float(scores[i]),
                }
            )
    return detections


class Motion:
    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=24, detectShadows=False)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def __call__(self, im):
        h, w = im.shape[:2]
        mask = self.bg.apply(im, learningRate=0.012)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for x, y, bw, bh, area in stats[1:]:
            if bw < 12 or bh < 10 or area < 100 or bw * bh > w * h * 0.22:
                continue
            aspect = bw / bh
            # coarse size cues give the motion baseline a class prediction
            cls = 1 if aspect > 2.7 and bw > 100 else 2 if bh > 92 else 3 if bh > 65 else 0
            out.append(
                {
                    "box": [x / w, y / h, (x + bw) / w, (y + bh) / h],
                    "cls": cls,
                    "score": min(0.99, float(area / (bw * bh))),
                }
            )
        return sorted(out, key=lambda d: -d["score"])[:100]
