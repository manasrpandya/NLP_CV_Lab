import argparse
from collections import Counter as Histogram
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from labcore import dev, dump
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.optimize import linear_sum_assignment

from veh.data import classes, end, fps, frame_ids, img_path, lines, read_xml, size, start, stride, test
from veh.detector import Motion, decode, model, pixels
from veh.track import Counter, Tracker, counts, iou

methods = ("motion", "coco", "tuned")
scale = np.array([*size, *size])


def normalise(objs):
    return [dict(o, box=(np.array(o["box"]) / scale).tolist()) for o in objs]


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def ignored(d, regions, truth):
    rect = np.array(d["box"]) * scale
    if any(iou(d["box"], o["box"]) >= 0.5 for o in truth):
        return False
    return any(
        max(0, min(rect[2], b[2]) - max(rect[0], b[0])) * max(0, min(rect[3], b[3]) - max(rect[1], b[1]))
        > area(rect) * 0.5
        for b in regions
    )


def ap(rows, key):
    coco = COCO()
    anns = []
    preds = []
    for image_id, row in enumerate(rows, 1):
        for o in row["gt"]:
            b = np.array(o["box"]) * scale
            anns.append(
                {
                    "id": len(anns) + 1,
                    "image_id": image_id,
                    "category_id": o["cls"] + 1,
                    "bbox": xywh(b),
                    "area": area(b),
                    "iscrowd": 0,
                }
            )
        for d in row[key]:
            if not ignored(d, row["regions"], row["gt"]):
                preds.append(
                    {
                        "image_id": image_id,
                        "category_id": d["cls"] + 1,
                        "score": d["score"],
                        "bbox": xywh(np.array(d["box"]) * scale),
                    }
                )
    coco.dataset = {
        "images": [{"id": n} for n in range(1, len(rows) + 1)],
        "annotations": anns,
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(classes)],
    }
    with redirect_stdout(StringIO()):
        coco.createIndex()
        dt = coco.loadRes(preds) if preds else COCO()
        if not preds:
            dt.dataset = {"images": coco.dataset["images"], "categories": coco.dataset["categories"]}
            dt.createIndex()
        ev = COCOeval(coco, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
    precision = ev.eval["precision"][:, :, :, 0, -1]
    out = {}
    for i, name in enumerate(classes):
        p = precision[:, :, i]
        support = sum(o["category_id"] == i + 1 for o in anns)
        out[name] = {
            "ap50": float(p[0].mean()) if support else None,
            "ap": float(p.mean()) if support else None,
            "precision50": p[0].tolist() if support else [],
            "support": support,
        }
    out["macro"] = {
        k: float(np.mean([out[n][k] for n in classes if out[n][k] is not None])) for k in ("ap50", "ap")
    }
    return out


def assignments(tracks, objects):
    if not tracks or not objects:
        return []
    overlaps = np.array([[iou(tr["box"], o["box"]) for o in objects] for tr in tracks])
    rr, cc = linear_sum_assignment(np.where(overlaps >= 0.5, 1 - overlaps, 100))
    return [(tracks[i], objects[j]) for i, j in zip(rr, cc) if overlaps[i, j] >= 0.5]


def track_sequence(rows, line, key):
    tracker, counter = Tracker(), Counter(line)
    last = {}
    switches = 0
    overlays = {}
    for row in rows:
        observed = tracker.update(row[key], (row["n"] - start) / fps)
        tracks = []
        for tr in observed:
            counter.update(tr.id, tr.cls, tr.box, tr.t, tr.hits)
            tracks.append({"id": tr.id, "cls": tr.cls, "box": tr.box})
        for tr, obj in assignments(tracks, row["gt"]):
            k = obj["id"]
            if k in last and last[k] != tr["id"]:
                switches += 1
            last[k] = tr["id"]
        overlays[row["n"]] = tracks
    return counter.events, switches, overlays


def count_score(ref, pred):
    truth, pred = np.array(counts(ref)), np.array(counts(pred))
    diff = np.abs(truth - pred)
    total = int(truth.sum())
    ae = abs(total - int(pred.sum()))
    return {
        "counts": pred.tolist(),
        "total": int(pred.sum()),
        "ae": ae,
        "ape": ae / total if total else None,
        "bin_mae": float(diff.mean()),
        "bin_wape": float(diff.sum() / total) if total else None,
    }


def infer(mdl, images, device, pretrained):
    x = torch.from_numpy(np.stack([pixels(im) for im in images])).to(device)
    with torch.inference_mode():
        out = mdl(x)
    return [
        decode(logits, boxes, pretrained)
        for logits, boxes in zip(out.logits.cpu().numpy(), out.pred_boxes.cpu().numpy())
    ]


def evaluate(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    device = dev()
    models = {"coco": model().eval().to(device), "tuned": model(False).eval().to(device)}
    models["tuned"].load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    results = {"protocol": {"start": start, "end": end, "stride": stride, "fps": fps}, "sequences": {}}
    failures = {}
    frames = []
    times = {k: 0.0 for k in methods}
    for seq in test:
        labels, regions, weather = read_xml(args.root / str(seq) / "labels.xml")
        ref = Counter(lines[seq])
        votes = {}
        for n in range(start, end + 1):
            for o in labels[n]:
                votes.setdefault(o["id"], Histogram())[o["cls"]] += 1
        for n in range(start, end + 1):
            for o in normalise(labels[n]):
                ref.update(o["id"], votes[o["id"]].most_common(1)[0][0], o["box"], (n - start) / fps)
        rows = [
            {"n": n, "gt": normalise(labels[n]), "regions": regions}
            for n in frame_ids(args.root, seq)
            if (n - start) % stride == 0
        ]
        motion = Motion()
        for i in range(0, len(rows), args.bs):
            batch = rows[i : i + args.bs]
            ims = [cv2.imread(str(img_path(args.root, seq, r["n"]))) for r in batch]
            t0 = perf_counter()
            for row, im in zip(batch, ims):
                row["motion"] = motion(im)
            times["motion"] += perf_counter() - t0
            for key, mdl in models.items():
                t0 = perf_counter()
                for row, ds in zip(batch, infer(mdl, ims, device, key == "coco")):
                    row[key] = ds
                times[key] += perf_counter() - t0
        record = {
            "weather": weather,
            "line": lines[seq],
            "frames": len(rows),
            "ref": counts(ref.events),
            "ref_total": len(ref.events),
            "events": {"ref": ref.events},
            "methods": {},
        }
        for key in methods:
            events, switches, overlays = track_sequence(rows, lines[seq], key)
            record["methods"][key] = dict(count_score(ref.events, events), switches=switches)
            record["events"][key] = events
            if key == "tuned":
                for row in rows:
                    unmatched = [
                        o
                        for o in row["gt"]
                        if not any(
                            iou(d["box"], o["box"]) >= 0.5 and d["cls"] == o["cls"]
                            for d in overlays[row["n"]]
                        )
                    ]
                    occlusion = unmatched if weather != "night" else []
                    for label, score in (
                        ("occlusion", max((o["occ"] for o in occlusion), default=0)),
                        ("night", len(unmatched) if weather == "night" else 0),
                    ):
                        if score > failures.get(label, {}).get("score", 0):
                            failures[label] = {
                                "score": score,
                                "seq": seq,
                                "frame": row["n"],
                                "misses": unmatched,
                                "tracks": overlays[row["n"]],
                            }
        results["sequences"][seq] = record
        frames.extend(rows)
        print(seq, weather, len(rows), record["ref_total"], record["methods"], flush=True)
    results["detectors"] = {}
    for key in methods:
        vals = [r["methods"][key] for r in results["sequences"].values()]
        results["detectors"][key] = {
            "ap": ap(frames, key),
            "count_mae": float(np.mean([v["ae"] for v in vals])),
            "count_mape": float(np.mean([v["ape"] for v in vals if v["ape"] is not None])),
            "bin_mae": float(np.mean([v["bin_mae"] for v in vals])),
            "switches": sum(v["switches"] for v in vals),
            "ms_per_frame": times[key] * 1000 / len(frames),
        }
    results["device"] = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    results["failures"] = failures
    dump(results, args.out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--ckpt", type=Path, default=Path("runs/best.pt"))
    cli.add_argument("--out", type=Path, default=Path("results/eval.json"))
    cli.add_argument("--bs", type=int, default=4)
    evaluate(cli.parse_args())
