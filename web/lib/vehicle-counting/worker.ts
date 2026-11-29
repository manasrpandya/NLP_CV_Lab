import * as ort from "onnxruntime-web/webgpu";
import { type Box, type Detection } from "./track.mjs";
import { inputSize, type Mode } from "./models";

type Backend = "webgpu" | "wasm";
export type Frame = { id: number; time: number; mode: Mode; forceWasm: boolean; rgba: Uint8ClampedArray };
type Job = Frame | { id: number; cancel: true };
export type Reply =
  | { id: number; kind: "progress" | "error"; text: string }
  | { id: number; kind: "frame"; time: number; detections: Detection[]; backend: Backend; ms: number };

const urls = {
  tuned: "https://huggingface.co/manasrpandya/traffic-det-onnx/resolve/main/onnx/model.onnx",
  coco: "https://huggingface.co/onnx-community/rtdetr_r18vd/resolve/f2bee7444f4c29003df7e9ef07c4c1c6632eca6f/onnx/model_quantized.onnx",
};
const labels = { tuned: [0, 1, 2, 3], coco: [2, 5, 7] };
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(3, navigator.hardwareConcurrency || 2) : 1;

let active: { mode: Mode; ep: Backend; session: ort.InferenceSession } | undefined;
let gpu: Promise<boolean> | undefined;
let latest = 0;
let loading: AbortController | undefined;
const bytes = new Map<Mode, Uint8Array>();
const downgraded = new Set<Mode>();

function send(reply: Reply) {
  self.postMessage(reply);
}

function progress(id: number, text: string) {
  send({ id, kind: "progress", text });
}

async function timeout<T>(task: Promise<T>, ms: number) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      task,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error("backend timeout")), ms);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

function hasGpu() {
  return gpu ??= (async () => {
    try {
      const nav = navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } };
      return !!(await timeout(nav.gpu?.requestAdapter() ?? Promise.resolve(null), 2000));
    } catch {
      return false;
    }
  })();
}

async function download(id: number, mode: Mode) {
  const hit = bytes.get(mode);
  if (hit) return hit;
  if (id !== latest) throw new Error("frame cancelled");
  progress(id, "downloading the detector for first use");
  const control = new AbortController();
  loading = control;
  const timer = setTimeout(() => control.abort(), 120000);
  try {
    const res = await fetch(urls[mode], { signal: control.signal });
    if (!res.ok || !res.body) throw new Error("model download failed");
    return await readModel(id, mode, res.body, Number(res.headers.get("content-length")));
  } finally {
    clearTimeout(timer);
    loading = undefined;
  }
}

async function readModel(id: number, mode: Mode, body: ReadableStream<Uint8Array>, total: number) {
  const reader = body.getReader();
  const parts = [];
  let received = 0;
  let prev = -5;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    const percent = Math.min(100, Math.floor(received / total * 100));
    if (total && percent >= prev + 5) {
      prev = percent;
      progress(id, `downloading the detector ${percent}%`);
    }
  }
  const model = new Uint8Array(received);
  let offset = 0;
  for (const part of parts) {
    model.set(part, offset);
    offset += part.length;
  }
  bytes.set(mode, model);
  return model;
}

async function session(id: number, mode: Mode, ep: Backend) {
  if (active?.mode === mode && active.ep === ep) return active.session;
  const model = await download(id, mode);
  if (id !== latest) throw new Error("frame cancelled");
  if (active) {
    const old = active;
    active = undefined;
    // a driver failure can also reject cleanup
    void old.session.release().catch(() => {});
  }
  progress(id, ep === "wasm" ? "starting the detector on the cpu" : "starting the detector on the gpu");
  const opening = ort.InferenceSession.create(model, { executionProviders: [ep] });
  let loaded;
  try {
    loaded = ep === "webgpu" ? await timeout(opening, 12000) : await opening;
  } catch (error) {
    void opening.then(s => s.release()).catch(() => {});
    throw error;
  }
  active = { mode, ep, session: loaded };
  return loaded;
}

function tensor(rgba: Uint8ClampedArray, side: number) {
  const n = side * side;
  const rgb = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) rgb[c * n + i] = rgba[4 * i + c] / 255;
  }
  return new ort.Tensor("float32", rgb, [1, 3, side, side]);
}

function decode(logits: Float32Array, boxes: Float32Array, mode: Mode) {
  const out: Detection[] = [];
  const cols = mode === "coco" ? 80 : 4;
  const clip = (n: number) => Math.min(1, Math.max(0, n));
  for (let q = 0; q < boxes.length / 4; q++) {
    const values = labels[mode].map(i => logits[q * cols + i]);
    const max = Math.max(...values);
    const score = 1 / (1 + Math.exp(-max));
    if (score < 0.12) continue;
    const [x, y, w, h] = boxes.subarray(q * 4, q * 4 + 4);
    const box: Box = [clip(x - w / 2), clip(y - h / 2), clip(x + w / 2), clip(y + h / 2)];
    if (box[2] > box[0] && box[3] > box[1]) out.push({ box, score, cls: values.indexOf(max) });
  }
  return out.sort((a, b) => b.score - a.score).slice(0, 100);
}

async function run(frame: Frame, ep: Backend) {
  const { id, mode, rgba, time } = frame;
  const model = await session(id, mode, ep);
  if (id !== latest) return;
  const t0 = performance.now();
  const input = tensor(rgba, inputSize[mode]);
  const pending = model.run({ pixel_values: input });
  let outputs;
  try {
    outputs = ep === "webgpu" ? await timeout(pending, 12000) : await pending;
    const detections = decode(outputs.logits.data as Float32Array, outputs.pred_boxes.data as Float32Array, mode);
    send({ id, kind: "frame", time, detections, backend: ep, ms: performance.now() - t0 });
  } finally {
    if (outputs) {
      input.dispose();
      Object.values(outputs).forEach(t => t.dispose());
    } else {
      void pending.then(out => Object.values(out).forEach(t => t.dispose()))
        .catch(() => {}).finally(() => input.dispose());
    }
  }
}

async function process(frame: Frame) {
  try {
    const ep = !frame.forceWasm && !downgraded.has(frame.mode) && await hasGpu() ? "webgpu" : "wasm";
    try {
      await run(frame, ep);
    } catch (error) {
      if (ep === "wasm" || frame.id !== latest || !bytes.has(frame.mode)) throw error;
      downgraded.add(frame.mode);
      await run(frame, "wasm");
    }
  } catch {
    send({ id: frame.id, kind: "error", text: "couldn’t run the detector. check your connection and try again." });
  }
}

let queue = Promise.resolve();
self.onmessage = ({ data }: MessageEvent<Job>) => {
  if (data.id > latest) {
    latest = data.id;
    loading?.abort();
  }
  if (!("cancel" in data)) {
    queue = queue.then(() => data.id === latest ? process(data) : undefined);
  }
};
