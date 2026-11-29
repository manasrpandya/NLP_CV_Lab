import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch
from labcore import dump

from har.constants import nframes
from har.models import deployable, models

model_repo = "manasrpandya/har-temporal-onnx"


@torch.inference_mode()
def export(mdl, path, test):
    torch.set_num_threads(1)
    md = {"features": {0: "batch", 1: "frames"}, "logits": {0: "batch"}}
    torch.onnx.export(
        mdl,
        (test[:1],),
        path,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes=md,
        opset_version=17,
        dynamo=False,
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    errors, nswap = {}, 0
    for k in range(1, nframes + 1):
        sub = test[:, :k].contiguous()
        ref = mdl(sub).numpy()
        (out,) = sess.run(None, {"features": sub.numpy()})
        errors[str(k)] = float(np.abs(ref - out).max())
        nswap += int((out.argmax(-1) != ref.argmax(-1)).sum())
    if max(errors.values()) > 1e-4 or nswap:
        raise RuntimeError(f"ONNX parity failed for {path}: {errors}, {nswap} changed predictions")
    vals = []
    for x in test[:96]:
        feed = {"features": x[None].numpy()}
        t = perf_counter()
        sess.run(None, feed)
        vals.append(1000 * (perf_counter() - t))
    return {
        "max_abs": errors,
        "changed_top1": nswap,
        "bytes": path.stat().st_size,
        "cpu_head_ms": float(np.median(vals)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, default=Path("runs/features/test.npz"))
    p.add_argument("--trained", type=Path, default=Path("runs/trained"))
    p.add_argument("--out", type=Path, default=Path("runs/onnx"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.features) as z:
        test = torch.from_numpy(z["x"])
    bench = {}
    with TemporaryDirectory(dir=args.out) as tmp:
        for key in deployable:
            mdl = models[key]().eval()
            mdl.load_state_dict(torch.load(args.trained / f"{key}.pt", weights_only=True))
            path = Path(tmp) / f"{key}.onnx"
            bench[key] = export(mdl, path, test)
            path.replace(args.out / path.name)
            print(f"{key}: {bench[key]}", flush=True)
    dump(bench, args.out / "parity.json")


if __name__ == "__main__":
    main()
