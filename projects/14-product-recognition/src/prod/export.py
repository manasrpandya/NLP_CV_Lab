import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import HfApi

from .data import fields, image, read, root, square
from .language import evaluate, guarded, lexicon, max_tokens, template
from .models import Probe, Title, TitleStep, mobile
from .recognise import Images, guesses, retrieval, targets

vision_repo = "manasrpandya/product-vision-onnx"
text_repo = "manasrpandya/product-title-onnx"


def write(obj, path):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def export(mdl, inputs, path, names, outputs, checks=(), atol=1e-4):
    mdl.eval()
    torch.onnx.export(
        mdl, inputs, path, input_names=names, output_names=outputs, opset_version=17, dynamo=False
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    error = 0
    with torch.inference_mode():
        for args in (inputs, *checks):
            y = mdl(*args)
            expected = (y,) if isinstance(y, torch.Tensor) else y
            result = sess.run(None, {k: x.numpy() for k, x in zip(names, args, strict=True)})
            for actual, t in zip(result, expected, strict=True):
                np.testing.assert_allclose(actual, t.numpy(), atol=atol, rtol=1e-3)
                error = max(error, float(np.max(np.abs(actual - t.numpy()))))
    return error


def sample_catalogue(rows, n):
    by_type = {}
    for i, row in enumerate(rows):
        by_type.setdefault(row[2][1], []).append(i)
    rng = random.Random(141)
    for group in by_type.values():
        rng.shuffle(group)
    indices = []
    while len(indices) < n:
        for group in by_type.values():
            if group:
                indices.append(group.pop())
                if len(indices) == n:
                    break
        if not any(by_type.values()):
            break
    return indices


def bundle(site, folds, feats, labels):
    out = site / "public" / "product-recognition"
    out.mkdir(parents=True, exist_ok=True)
    cat = sample_catalogue(folds[0], 256)
    samples = []
    seen = set()
    for row in folds[-1]:
        kind = row[2][1]
        if kind not in seen:
            samples.append(row)
            seen.add(kind)
        if len(samples) == 8:
            break

    def asset(row, dim):
        name = f"{row[0]}.webp"
        im = square(image(row)).resize((dim, dim))
        im.save(out / name, "WEBP", quality=88)
        return {"id": row[0], "file": name, "title": row[1], "type": labels[1][row[2][1]]}

    meta = {"catalogue": [asset(folds[0][i], 96) for i in cat], "samples": [asset(r, 192) for r in samples]}
    (root / "vision").mkdir(exist_ok=True)
    feats[0][cat].numpy().astype("<f4").tofile(root / "vision" / "catalogue.f32")
    (out / "catalogue.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n")
    return cat


def run(site, push):
    torch.set_num_threads(2)
    torch.manual_seed(14)
    folds, labels = read()
    sizes = list(map(len, labels))
    y = targets(folds)
    clip = torch.load(root / "clip.pt")
    pr = torch.load(root / "probe.pt")
    mb = torch.load(root / "mobile.pt")
    txt = torch.load(root / "title.pt")
    ref = torch.load(root / "reference.pt")
    vision, title = root / "vision", root / "title"
    vision.mkdir(exist_ok=True)
    title.mkdir(exist_ok=True)
    cat = bundle(site, folds, clip["feats"], labels)
    p = Probe(sizes)
    p.load_state_dict(pr["model"])
    m = mobile(sizes, pretrained=False)
    m.load_state_dict(mb["model"])
    t = Title(sizes, len(txt["vocab"]))
    t.load_state_dict(txt["model"])
    ims = Images(folds[-1][:16], False)
    mobile_inputs = [(im.unsqueeze(0),) for im, _ in ims]
    errors = {
        "probe": export(p, (clip["feats"][-1][:1],), vision / "probe.onnx", ["embedding"], ["logits"]),
        "mobile": export(
            m,
            mobile_inputs[0],
            vision / "mobile.onnx",
            ["pixels"],
            ["logits"],
            checks=mobile_inputs[1:],
            atol=0.03,
        ),
        "title": export(
            TitleStep(t),
            (y[-1][:1], torch.ones(1, 1, dtype=torch.long), torch.zeros(1, 1, 128), torch.ones(1, 1, 1)),
            title / "title.onnx",
            ["attrs", "token", "state", "first"],
            ["logits", "next_state"],
        ),
    }
    write(
        {
            "labels": labels,
            "fields": fields,
            "sizes": sizes,
            "weights": clip["weights"].tolist(),
            "temperature": {
                "probe": pr["temperature"],
                "zero": pr["zero_temperature"],
                "mobile": mb["temperature"],
            },
        },
        vision / "config.json",
    )
    lex = lexicon(labels)
    write(
        {
            "vocab": txt["vocab"],
            "max_tokens": max_tokens,
            "width": 128,
            "lexicon": lex,
        },
        title / "config.json",
    )
    pred = guesses(pr["logits"][-1], sizes).tolist()
    vals = [[group[i] for group, i in zip(labels, row, strict=True)] for row in pred]
    gold = [row[1] for row in folds[-1]]
    caps = {"template": [template(v) for v in vals], "title": txt["captions"], "blip": ref}
    caps["guarded"] = [guarded(t, a, labels, lex) for t, a in zip(caps["title"], pred, strict=True)]
    train, _, test = clip["feats"]
    res = {
        "splits": [len(r) for r in folds],
        "classes": dict(zip(fields, sizes, strict=True)),
        "recognition": {"zero": pr["zero"], "probe": pr["metrics"], "mobile": mb["metrics"]},
        "retrieval": {"train": pr["retrieval"], "demo": retrieval(train[cat], test, y[0][cat], y[-1])},
        "titles": {k: evaluate(v, gold, pred, labels) for k, v in caps.items()},
        "parity": errors,
        "sizes_mb": {p.name: p.stat().st_size / 1e6 for p in (*vision.glob("*.onnx"), *title.glob("*.onnx"))},
    }
    rng = random.Random(142)
    rows = []
    audit = root / "audit"
    audit.mkdir(exist_ok=True)
    for j, i in enumerate(sorted(rng.sample(range(len(gold)), 20))):
        sku = folds[-1][i][0]
        square(image(folds[-1][i])).resize((150, 150)).save(audit / f"{j:02d}.jpg")
        rows.append({"sku": sku, "gold": gold[i], "pred": vals[i], **{k: v[i] for k, v in caps.items()}})
    write(rows, audit / "samples.json")
    write(res, Path("results/metrics.json"))
    site_results = site / "lib" / "product-recognition"
    site_results.mkdir(parents=True, exist_ok=True)
    write({k: res[k] for k in ("recognition", "retrieval", "titles")}, site_results / "results.json")
    if push:
        api = HfApi()
        for repo, folder in ((vision_repo, vision), (text_repo, title)):
            shutil.copyfile(Path("model_cards") / f"{folder.name}.md", folder / "README.md")
            api.create_repo(repo, exist_ok=True)
            api.upload_folder(repo_id=repo, folder_path=folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--site", type=Path, default=Path("../../web"))
    p.add_argument("--push", action="store_true")
    args = p.parse_args()
    run(args.site, args.push)
