import * as ort from "onnxruntime-web/webgpu";
import { detectLines } from "./classic";
import { type Box, type Region, makeGrid, suppress, uprightCrop } from "./geometry";
import type { Reply, Request } from "./protocol";

ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

const models = {
  detection: { repo: "table-transformer-detection", size: 800, labels: ["table", "table rotated"] },
  structure: { repo: "table-transformer-structure-recognition", size: 1000, labels: [
    "table", "table column", "table row", "table column header", "table projected row header", "table spanning cell",
  ] },
};
type Kind = keyof typeof models;
type Backend = "webgpu" | "wasm";
type Session = { engine: ort.InferenceSession; backend: Backend };
type Status = (text: string) => void;
const sessions = new Map<Kind, Session>();
let gpuFailed = false;

async function timed<T>(promise: Promise<T>, ms: number) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([promise, new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error("the graphics processor took too long")), ms);
    })]);
  } finally {
    clearTimeout(timer);
  }
}

async function getSession(kind: Kind, backend: Backend, status: Status) {
  const prior = sessions.get(kind);
  if (prior?.backend === backend) return prior.engine;
  const file = backend === "webgpu" ? "model_fp16.onnx" : "model_quantized.onnx";
  const url = `https://huggingface.co/Xenova/${models[kind].repo}/resolve/main/onnx/${file}`;
  const name = kind === "detection" ? "table finder" : "grid reader";
  status(`downloading the ${name} (first use)`);
  const response = await fetch(url, { signal: AbortSignal.timeout(240_000) });
  if (!response.ok || !response.body) throw new Error(`could not download the ${name} (${response.status})`);
  const reader = response.body.getReader();
  const total = Number(response.headers.get("content-length"));
  const chunks: Uint8Array[] = [];
  let bytes = 0, last = -1;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    bytes += value.length;
    const progress = total ? Math.min(100, Math.floor(100 * bytes / total)) : Math.floor(bytes / 1e6);
    if (last !== progress) {
      status(`downloading the ${name} · ${progress}${total ? "%" : " MB"}`);
      last = progress;
    }
  }
  const buffer = new Uint8Array(bytes);
  let pos = 0;
  for (const chunk of chunks) {
    buffer.set(chunk, pos);
    pos += chunk.length;
  }
  status(`starting the ${name}`);
  const loading = ort.InferenceSession.create(buffer, { executionProviders: [backend] });
  const engine = await (backend === "webgpu" ? timed(loading, 25_000) : loading).catch(error => {
    void loading.then(session => session.release()).catch(() => {});
    throw error;
  });
  if (prior) void prior.engine.release().catch(() => {});
  sessions.set(kind, { engine, backend });
  return engine;
}

function feeds(engine: ort.InferenceSession, im: ImageBitmap | OffscreenCanvas, size: number) {
  const scale = size / Math.max(im.width, im.height);
  const w = Math.max(1, Math.round(im.width * scale));
  const h = Math.max(1, Math.round(im.height * scale));
  const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true })!;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(im, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const n = w * h;
  const rgb = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    rgb[i] = (rgba[i * 4] / 255 - 0.485) / 0.229;
    rgb[i + n] = (rgba[i * 4 + 1] / 255 - 0.456) / 0.224;
    rgb[i + 2 * n] = (rgba[i * 4 + 2] / 255 - 0.406) / 0.225;
  }
  const args: Record<string, ort.Tensor> = { pixel_values: new ort.Tensor("float32", rgb, [1, 3, h, w]) };
  const mask = engine.inputMetadata.find(x => x.name === "pixel_mask");
  if (mask?.isTensor) {
    args.pixel_mask = mask.type === "int64"
      ? new ort.Tensor("int64", new BigInt64Array(n).fill(BigInt(1)), [1, h, w])
      : new ort.Tensor("bool", new Uint8Array(n).fill(1), [1, h, w]);
  }
  return args;
}

async function predict(kind: Kind, im: ImageBitmap | OffscreenCanvas, backend: Backend, status: Status) {
  let out: ort.InferenceSession.OnnxValueMapType;
  const { size, labels } = models[kind];
  const run = async (ep: Backend) => {
    const engine = await getSession(kind, ep, status);
    status(kind === "detection" ? "finding tables" : "finding rows and columns");
    const task = engine.run(feeds(engine, im, size));
    return ep === "webgpu" ? timed(task, 25_000) : task;
  };
  try {
    out = await run(gpuFailed ? "wasm" : backend);
  } catch (error) {
    if (backend === "wasm" || gpuFailed) throw error;
    gpuFailed = true;
    status("switching to the processor");
    out = await run("wasm");
  }
  const regions: Region[] = [];
  const scores = out.logits.data as Float32Array;
  const boxes = out.pred_boxes.data as Float32Array;
  const step = labels.length + 1;
  for (let i = 0; i < scores.length; i += step) {
    let label = 0;
    for (let k = 1; k < labels.length; k++) if (scores[i + k] > scores[i + label]) label = k;
    let den = 0;
    for (let k = 0; k < step; k++) den += Math.exp(scores[i + k] - scores[i + label]);
    const score = 1 / den;
    if (score < (kind === "detection" ? 0.65 : 0.5)) continue;
    const [x, y, w, h] = boxes.subarray(i / step * 4, i / step * 4 + 4);
    const clip = (v: number) => Math.max(0, Math.min(1, v));
    regions.push({ label: labels[label], score, box: [
      clip(x - w / 2) * im.width, clip(y - h / 2) * im.height,
      clip(x + w / 2) * im.width, clip(y + h / 2) * im.height,
    ] });
  }
  return regions;
}

async function chooseBackend(wasm: boolean): Promise<Backend> {
  if (wasm || gpuFailed) return "wasm";
  const gpu = (navigator as unknown as {
    gpu?: { requestAdapter(): Promise<{ features: Set<string> } | null> };
  }).gpu;
  const adapter = await timed(gpu?.requestAdapter() ?? Promise.resolve(null), 3000).catch(() => null);
  return adapter?.features.has("shader-f16") ? "webgpu" : "wasm";
}

let queued: Request | null = null;
let busy = false;
let latest = 0;

async function extract({ id, image, mode, wasm }: Request) {
  const status = (text: string) => {
    if (latest === id) postMessage({ id, type: "status", text } satisfies Reply);
  };
  const im = await createImageBitmap(image);
  try {
    if (im.width * im.height > 40_000_000) throw new Error("this image is too large to process in the browser");
    const backend = await chooseBackend(wasm);
    status("finding tables");
    const all = mode === "lines" ? detectLines(im) : suppress(await predict("detection", im, backend, status), 0.65);
    const found = all.sort((a, b) => a.box[1] - b.box[1] || a.box[0] - b.box[0]);
    const tables = [];
    for (const region of found) {
      if (latest !== id) return;
      const [x, y, x2, y2] = region.box;
      const padding = Math.max(12, Math.ceil(0.024 * Math.max(im.width, im.height)));
      const crop: Box = [
        Math.max(0, Math.floor(x - padding)), Math.max(0, Math.floor(y - padding)),
        Math.min(im.width, Math.ceil(x2 + padding)), Math.min(im.height, Math.ceil(y2 + padding)),
      ];
      const rotated = region.label === "table rotated";
      const local = uprightCrop(im, crop, rotated);
      const cells = makeGrid(await predict("structure", local, backend, status));
      tables.push({ region, crop, rotated, cells });
    }
    if (latest === id) {
      const reply: Reply = { id, type: "result", tables, width: im.width, height: im.height };
      postMessage(reply);
    }
  } finally {
    im.close();
  }
}

self.onmessage = async (event: MessageEvent<Request>) => {
  queued = event.data;
  latest = queued.id;
  if (busy) return;
  busy = true;
  while (queued) {
    const job = queued;
    queued = null;
    try {
      await extract(job);
    } catch (err) {
      if (latest === job.id) {
        const reply: Reply = { id: job.id, type: "error", text: err instanceof Error ? err.message : String(err) };
        postMessage(reply);
      }
    }
  }
  busy = false;
};
