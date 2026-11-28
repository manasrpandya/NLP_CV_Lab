import ast
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from lmk.data import crop, fetch, mean, root, square, std
from lmk.model import decode

hub = "https://huggingface.co/SeasonEngine/Vision/resolve/main"
cascade_file = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
meanface_url = "https://raw.githubusercontent.com/yakhyo/pipnet-onnx/main/model/meanface.py"


def session(p, threads=2):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])


def load_detector():
    return session(fetch(f"{hub}/Ultraface_version-RFB-320.onnx", root / "ultraface.onnx"))


def detect_faces(detector, im, threshold=0.70):
    h, w = im.shape[:2]
    x = (cv2.resize(im, (320, 240)).astype(np.float32) - 127) / 128
    probs, boxes = detector.run(["scores", "boxes"], {"input": x.transpose(2, 0, 1)[None]})
    ids = np.flatnonzero(probs[0, :, 1] >= threshold)
    refs = boxes[0, ids].clip(0, 1) * [w, h, w, h]
    spec = [np.r_[b[:2], b[2:] - b[:2]].tolist() for b in refs]
    keep = cv2.dnn.NMSBoxes(spec, probs[0, ids, 1].tolist(), threshold - 1e-5, 0.3)
    return refs[np.asarray(keep, dtype=int).reshape(-1)[:20]]


def haar():
    mdl = cv2.CascadeClassifier(str(cascade_file))
    if mdl.empty():
        raise ValueError(f"missing cascade {cascade_file}")
    return mdl


def detect_eyes(mdl, im):
    gray = cv2.cvtColor(im[: round(im.shape[0] * 0.68)], cv2.COLOR_RGB2GRAY)
    xywh = mdl.detectMultiScale(gray, scaleFactor=1.10, minNeighbors=3, minSize=(20, 20))
    a = np.asarray(xywh).reshape(-1, 4)
    return np.column_stack((a[:, :2], a[:, 2:] + a[:, :2]))


def landmarks(mdl, ims):
    x = ims.transpose(0, 3, 1, 2).astype(np.float32)
    return decode(mdl.run(["heatmaps"], {"pixels": x})[0])


class PipNet:
    def __init__(self):
        self.mdl = session(fetch(f"{hub}/Pipnet_r18_wflw_98.onnx", root / "pipnet.onnx"))
        src = fetch(meanface_url, root / "pipnet-meanface.py").read_text()
        tree = ast.parse(src)
        value = next(
            node.value
            for node in tree.body
            if isinstance(node, ast.AnnAssign) and node.target.id == "MEANFACE_WFLW_98"
        )
        xy = np.array(ast.literal_eval(value)).reshape(98, 2)
        dist = ((xy[:, None] - xy[None, :]) ** 2).sum(-1)
        ns = np.argsort(dist, axis=-1)[:, 1:11]
        rev = [np.flatnonzero(ns.ravel() == i) for i in range(98)]
        width = max(map(len, rev))
        self.rev = np.stack([np.resize(idx, width) for idx in rev])

    def __call__(self, im):
        x = (cv2.resize(im, (256, 256)).astype(np.float32) / 255 - mean) / std
        cls, vx, vy, nx, ny = self.mdl.run(None, {"input": x.transpose(2, 0, 1)[None]})
        k = cls.reshape(98, 64).argmax(-1)
        ids = np.arange(98)
        cell = np.stack((k % 8, k // 8), axis=-1)
        own = np.stack([v.reshape(98, 64)[ids, k] for v in (vx, vy)], axis=-1)
        nb = np.stack([v.reshape(98, 10, 64)[ids, :, k] for v in (nx, ny)], axis=-1)
        nb = (nb + cell[:, None]).reshape(980, 2)[self.rev]
        return (own + cell + nb.sum(axis=1)) / (8 * (1 + nb.shape[1]))


def in_frames(mdl, im, boxes):
    frames = np.array([square(box) for box in boxes])
    parts = np.array([crop(im, frame) for frame in frames])
    xy = landmarks(mdl, parts)
    return xy * frames[:, None, 2:] + frames[:, None, :2]
