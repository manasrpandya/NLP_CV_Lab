import { AutoProcessor, env, RawImage, type Tensor } from "@huggingface/transformers";
import * as ort from "onnxruntime-web/webgpu";

import { frameCount, labels, winner, type Backend, type Method, type Prediction, type Reply, type Request } from "./types";

const dims = 384;
const encoder = "onnx-community/dinov2-small";
const revision = "8b1f705a3a7f6f062f6bdd21986c1583d3ef105d";
const hub = "https://huggingface.co";
const headRepo = `${hub}/manasrpandya/har-temporal-onnx/resolve/96dedcdcbfa5048f84f67bc30aa1fb31532629dd`;

env.allowLocalModels = false;
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

type Job = Extract<Request, { kind: "run" }>;
type Engine = { provider: Backend; images: ort.InferenceSession; heads: Map<Method, ort.InferenceSession> };
let model: Engine | undefined;
let processor: Awaited<ReturnType<typeof AutoProcessor.from_pretrained>> | undefined;
let cached: { clip: number; rows: Float32Array[] } | undefined;
let gpu: Promise<boolean> | undefined;
let useWasm = false;
let latest = -1;
let activeClip = -1;
let queue: Promise<void> = Promise.resolve();

function send(out: Reply) {
  if (out.id === latest) self.postMessage(out);
}

function progress(id: number, text: string, pct?: number) {
  send({ id, kind: "progress", text, pct });
}

async function bounded<T>(work: Promise<T>, ms: number) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      work,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error("model start timed out")), ms);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

function hasGpu() {
  return gpu ??= (async () => {
    type Adapter = { features: { has(name: string): boolean } };
    const webgpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<Adapter | null> } }).gpu;
    if (!webgpu) return false;
    try {
      const adapter = await bounded(webgpu.requestAdapter(), 2500);
      return !!adapter?.features.has("shader-f16");
    } catch {
      return false;
    }
  })();
}

async function modelBytes(id: number, url: string, name: string) {
  const cache = await self.caches?.open("har-models-v1").catch(() => undefined);
  const saved = await cache?.match(url).catch(() => undefined);
  if (saved) return new Uint8Array(await saved.arrayBuffer());

  const label = `downloading the ${name}`;
  progress(id, label);
  const resp = await fetch(url, { signal: AbortSignal.timeout(90000) });
  if (!resp.ok) throw new Error(`${name} download returned ${resp.status}`);
  if (cache) void cache.put(url, resp.clone()).catch(() => {});
  const total = Number(resp.headers.get("content-length"));
  if (!resp.body || !total || resp.headers.get("content-encoding")) return new Uint8Array(await resp.arrayBuffer());

  const reader = resp.body.getReader();
  const bytes = new Uint8Array(total);
  let pos = 0;
  let last = -1;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes.set(value, pos);
    pos += value.length;
    const pct = Math.min(100, Math.floor(100 * pos / total));
    if (pct !== last) progress(id, label, pct);
    last = pct;
  }
  if (pos !== total) throw new Error(`${name} download ended early`);
  return bytes;
}

async function session(bytes: Uint8Array, provider: Backend) {
  const work = ort.InferenceSession.create(bytes, { executionProviders: [provider] });
  if (provider === "wasm") return work;
  try {
    return await bounded(work, 20000);
  } catch (error) {
    void work.then((s) => s.release()).catch(() => {});
    throw error;
  }
}

function release() {
  const old = model;
  model = undefined;
  cached = undefined;
  if (!old) return;
  for (const s of [old.images, ...old.heads.values()]) void s.release().catch(() => {});
}

async function init(id: number, provider: Backend) {
  if (model?.provider === provider) return model;
  release();
  progress(id, "loading the frame reader");
  processor ??= await AutoProcessor.from_pretrained(encoder, { revision });
  const variant = provider === "webgpu" ? "fp16" : "quantized";
  const bytes = await modelBytes(id, `${hub}/${encoder}/resolve/${revision}/onnx/model_${variant}.onnx`, "frame model");
  progress(id, "starting the frame model");
  model = { provider, images: await session(bytes, provider), heads: new Map() };
  return model;
}

async function headFor(req: Job, engine: Engine) {
  const found = engine.heads.get(req.method);
  if (found) return found;
  const bytes = await modelBytes(req.id, `${headRepo}/${req.method}.onnx`, "activity model");
  const head = await session(bytes, engine.provider);
  engine.heads.set(req.method, head);
  return head;
}

function probabilities(data: Float32Array) {
  if (data.length !== labels.length) throw new Error("unexpected classifier dimensions");
  const max = Math.max(...data);
  const exp = Array.from(data, (v) => Math.exp(v - max));
  const total = exp.reduce((a, b) => a + b, 0);
  if (!Number.isFinite(total) || !total) throw new Error("invalid classifier scores");
  return exp.map((v) => v / total);
}

async function encode(req: Job, engine: Engine) {
  if (cached?.clip === req.clip) return cached.rows;
  const rows: Float32Array[] = [];
  for (const im of req.images) {
    // method switches reuse this clip's frame features
    if (activeClip !== req.clip) return;
    progress(req.id, `reading frame ${rows.length + 1} of ${frameCount}`);
    const { pixel_values: px } = await processor!(await RawImage.fromBlob(im)) as { pixel_values: Tensor };
    const feeds = { pixel_values: new ort.Tensor("float32", px.data as Float32Array, px.dims) };
    const run = engine.images.run(feeds, ["last_hidden_state"]);
    const { last_hidden_state: state } = engine.provider === "webgpu" ? await bounded(run, 15000) : await run;
    const data = state.data;
    if (state.dims.at(-1) !== dims || !(data instanceof Float32Array)) throw new Error("unexpected frame features");
    rows.push(data.slice(0, dims));
  }
  cached = { clip: req.clip, rows };
  return rows;
}

async function predict(req: Job, provider: Backend): Promise<Prediction | undefined> {
  const engine = await init(req.id, provider);
  if (req.id !== latest) return;
  const head = await headFor(req, engine);
  if (req.id !== latest) return;
  const frames = await encode(req, engine);
  if (!frames || req.id !== latest) return;
  progress(req.id, "checking the timeline and key frames");

  async function classify(rows: Float32Array[]) {
    const f = new Float32Array(rows.length * dims);
    rows.forEach((row, i) => f.set(row, i * dims));
    const run = head.run({ features: new ort.Tensor("float32", f, [1, rows.length, dims]) }, ["logits"]);
    const out = provider === "webgpu" ? await bounded(run, 10000) : await run;
    return probabilities(out.logits.data as Float32Array);
  }

  const scores = await classify(frames);
  const top = winner(scores);
  const timeline: number[][] = [];
  const impact: number[] = [];
  for (let i = 0; i < frames.length; i++) {
    if (req.id !== latest) return;
    timeline.push(i + 1 === frames.length ? scores : await classify(frames.slice(0, i + 1)));
    const without = await classify(frames.filter((_, j) => j !== i));
    impact.push(scores[top] - without[top]);
  }
  return { scores, timeline, impact, backend: provider };
}

async function run(req: Job) {
  if (req.id !== latest) return;
  try {
    let out: Prediction | undefined;
    if (!req.forceWasm && !useWasm && await hasGpu()) {
      try {
        out = await predict(req, "webgpu");
      } catch (error) {
        console.warn("activity model GPU failed", error);
        release();
        useWasm = true;
        progress(req.id, "switching to the CPU");
        out = await predict(req, "wasm");
      }
    } else {
      out = await predict(req, "wasm");
    }
    if (out) send({ id: req.id, kind: "result", prediction: out });
  } catch (error) {
    console.warn("activity model failed", error);
    send({ id: req.id, kind: "error", text: "the model couldn’t finish. check your connection and retry." });
  }
}

self.onmessage = ({ data }: MessageEvent<Request>) => {
  if (data.id < latest) return;
  latest = data.id;
  activeClip = data.clip;
  if (data.kind === "run") queue = queue.then(() => run(data));
};
