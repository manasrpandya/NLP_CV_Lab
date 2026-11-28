import * as ort from "onnxruntime-web/webgpu";

import { detectEyes, type Cascade } from "./cascade";
import { decode, iou, square, type Box, type Face, type Frame, type Mode } from "./geometry";

export type Job = { id: number; src: string | Blob; mode: Mode; forceWasm: boolean };
export type Event =
  | { id: number; kind: "progress"; text: string }
  | { id: number; kind: "done"; width: number; height: number; faces: Face[]; backend: string }
  | { id: number; kind: "error"; text: string };

type Model = "faces" | "points";
type Backend = "webgpu" | "wasm";

const urls: Record<Model, string> = {
  faces: "https://huggingface.co/SeasonEngine/Vision/resolve/main/Ultraface_version-RFB-320.onnx",
  points: "https://huggingface.co/manasrpandya/face-landmarks-onnx/resolve/main/landmarks.onnx",
};
const labels = { faces: "face finder", points: "landmark model" };
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

const send = (data: Event) => self.postMessage(data);
const progress = (id: number, text: string) => send({ id, kind: "progress", text });
const models = new Map<Model, Uint8Array>();
const sessions = new Map<string, ort.InferenceSession>();
let cascade: Cascade | undefined;
let disableGpu = false;

async function timeout<T>(p: Promise<T>, ms = 15000): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([p, new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error("gpu timed out")), ms);
    })]);
  } finally {
    clearTimeout(timer);
  }
}

async function provider(forceWasm: boolean): Promise<Backend> {
  if (forceWasm || disableGpu) return "wasm";
  try {
    const gpu = (navigator as unknown as { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
    if (gpu && await timeout(gpu.requestAdapter(), 2000)) return "webgpu";
  } catch {
    disableGpu = true;
  }
  return "wasm";
}

async function getSession(id: number, model: Model, ep: Backend) {
  const key = `${model}:${ep}`;
  const ready = sessions.get(key);
  if (ready) return ready;
  let bin = models.get(model);
  if (!bin) {
    progress(id, `downloading the ${labels[model]} (first use)`);
    const r = await fetch(urls[model]);
    if (!r.ok || !r.body) throw new Error("download failed");
    const total = Number(r.headers.get("content-length"));
    const reader = r.body.getReader();
    const parts = [];
    let got = 0;
    let last = -10;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      got += value.length;
      const pct = Math.floor(100 * got / total);
      if (total && pct >= last + 5) {
        last = pct;
        progress(id, `downloading the ${labels[model]} ${Math.min(pct, 100)}% (first use)`);
      }
    }
    bin = new Uint8Array(got);
    let off = 0;
    for (const part of parts) {
      bin.set(part, off);
      off += part.length;
    }
    models.set(model, bin);
  }
  progress(id, `starting the ${labels[model]}`);
  const opening = ort.InferenceSession.create(bin, { executionProviders: [ep] });
  const session = ep === "webgpu" ? await timeout(opening) : await opening;
  sessions.set(key, session);
  return session;
}

function raster(im: ImageBitmap, w: number, h: number, frame?: Frame) {
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d", { alpha: false, willReadFrequently: true })!;
  if (frame) {
    const s = w / frame.side;
    ctx.drawImage(im, -frame.x * s, -frame.y * s, im.width * s, im.height * s);
  } else {
    ctx.drawImage(im, 0, 0, w, h);
  }
  return canvas;
}

function tensor(canvas: OffscreenCanvas, normalize: boolean) {
  const { width: w, height: h } = canvas;
  const rgba = canvas.getContext("2d")!.getImageData(0, 0, w, h).data;
  const n = w * h;
  const out = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < n; i++) {
      const v = rgba[4 * i + c];
      out[c * n + i] = normalize ? (v - 127) / 128 : v;
    }
  }
  return new ort.Tensor("float32", out, [1, 3, h, w]);
}

function select(scores: Float32Array, boxes: Float32Array, w: number, h: number) {
  const pick: { p: number; box: Box }[] = [];
  const clip = (v: number) => Math.max(0, Math.min(1, v));
  for (let i = 0; i < scores.length / 2; i++) {
    const p = scores[2 * i + 1];
    if (p < 0.70) continue;
    const j = i * 4;
    const box: Box = [clip(boxes[j]) * w, clip(boxes[j + 1]) * h, clip(boxes[j + 2]) * w, clip(boxes[j + 3]) * h];
    if (box[2] > box[0] && box[3] > box[1]) pick.push({ p, box });
  }
  const keep: Box[] = [];
  for (const { box } of pick.sort((a, b) => b.p - a.p)) {
    if (keep.every((b) => iou(b, box) <= 0.3)) keep.push(box);
    if (keep.length === 20) break;
  }
  return keep.sort((a, b) => a[0] - b[0]);
}

async function run(job: Job, im: ImageBitmap, ep: Backend) {
  const { id, mode } = job;
  const { width, height } = im;
  const detector = await getSession(id, "faces", ep);
  progress(id, "finding faces");
  const found = detector.run({ input: tensor(raster(im, 320, 240), true) });
  const { scores, boxes } = ep === "webgpu" ? await timeout(found) : await found;
  const keep = select(scores.data as Float32Array, boxes.data as Float32Array, width, height);
  const faces: Face[] = [];
  if (keep.length && mode === "haar" && !cascade) {
    progress(id, "loading the eye detector");
    const r = await fetch("/facial-landmarks/eye-cascade.json");
    if (!r.ok) throw new Error("eye cascade download failed");
    cascade = await r.json() as Cascade;
  }
  const net = keep.length && mode === "landmarks" ? await getSession(id, "points", ep) : null;
  for (const [i, box] of keep.entries()) {
    progress(id, `checking face ${i + 1} of ${keep.length}`);
    const frame = square(box);
    const face = raster(im, 128, 128, frame);
    if (net) {
      const run = net.run({ pixels: tensor(face, false) });
      const { heatmaps } = ep === "webgpu" ? await timeout(run) : await run;
      faces.push({ box, points: decode(heatmaps.data as Float32Array, frame) });
    } else {
      const eyes = detectEyes(cascade!, face).map(([a, b, c, d]): Box => [
        frame.x + a * frame.side / 128, frame.y + b * frame.side / 128,
        frame.x + c * frame.side / 128, frame.y + d * frame.side / 128,
      ]);
      faces.push({ box, eyes });
    }
  }
  send({ id, kind: "done", width, height, faces, backend: ep });
}

async function process(job: Job) {
  let bitmap: ImageBitmap | undefined;
  try {
    const src = typeof job.src === "string" ? await fetch(job.src).then((r) => r.blob()) : job.src;
    bitmap = await createImageBitmap(src);
  } catch {
    send({ id: job.id, kind: "error", text: "this photo could not be opened. try a jpg, png or webp." });
    return;
  }
  try {
    const ep = await provider(job.forceWasm);
    try {
      await run(job, bitmap, ep);
    } catch (error) {
      if (ep === "wasm") throw error;
      disableGpu = true;
      progress(job.id, "switching to the cpu");
      await run(job, bitmap, "wasm");
    }
  } catch (error) {
    console.warn("face demo:", error);
    send({ id: job.id, kind: "error", text: "the face models could not start. check your connection and retry." });
  } finally {
    bitmap.close();
  }
}

let latest: Job | undefined;
let running = false;
self.onmessage = async ({ data }: MessageEvent<Job>) => {
  latest = data;
  if (running) return;
  running = true;
  try {
    while (latest) {
      const job = latest;
      latest = undefined;
      await process(job);
    }
  } finally {
    running = false;
  }
};
