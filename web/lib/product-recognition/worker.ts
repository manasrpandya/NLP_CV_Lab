import * as ort from "onnxruntime-web/webgpu";
import type { Mode, Reply, Request, Result } from "./types";

const hub = "https://huggingface.co";
const vision = `${hub}/manasrpandya/product-vision-onnx/resolve/daac66fdd8d3a0d8c04df0dd0898a0f17e4a4b0e`;
const language = `${hub}/manasrpandya/product-title-onnx/resolve/1f25bbe80586b624b7472e16fb6f7991a3fad48a`;
const clip = `${hub}/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model`;
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

type Backend = Result["backend"];
type Vision = { labels: string[][]; fields: string[]; weights: number[][]; temperature: Record<Mode, number[]> };
type Language = { vocab: string[]; width: number; max_tokens: number; lexicon: [string[], number, number][] };
const sessions = new Map<string, ort.InferenceSession>();
let metadata: { vision: Vision; language: Language; catalogue: Float32Array } | undefined;
let features: { key: number; backend: Backend; x: Float32Array } | undefined;
let withoutGpu = false;

function send(msg: Reply) {
  self.postMessage(msg);
}

async function deadline<T>(work: Promise<T>, ms: number) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      work,
      new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error("gpu timeout")), ms); }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

async function gpuAvailable() {
  try {
    const nav = navigator as Navigator & { gpu?: { requestAdapter(): Promise<{ features: Set<string> } | null> } };
    if (!nav.gpu) return false;
    return (await deadline(nav.gpu.requestAdapter(), 2500))?.features.has("shader-f16") ?? false;
  } catch {
    return false;
  }
}

async function get(url: string) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`download failed (${r.status})`);
  return r;
}

async function load(id: number, url: string, name: string) {
  const message = `loading ${name}`;
  send({ id, kind: "progress", message });
  const cache = await caches.open("product-recognition-v1").catch(() => undefined);
  const cached = await cache?.match(url).catch(() => undefined);
  if (cached) return new Uint8Array(await cached.arrayBuffer());
  const r = await get(url);
  const total = Number(r.headers.get("content-length"));
  if (cache) void cache.put(url, r.clone()).catch(() => undefined);
  if (!r.body || !total || r.headers.get("content-encoding")) return new Uint8Array(await r.arrayBuffer());
  const bytes = new Uint8Array(total);
  const reader = r.body.getReader();
  let pos = 0;
  let last = -1;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    bytes.set(value, pos);
    pos += value.length;
    const percent = Math.round(100 * pos / total);
    if (percent >= last + 2 || pos === total) {
      send({ id, kind: "progress", message, percent });
      last = percent;
    }
  }
  if (pos !== total) throw new Error("incomplete model download");
  return bytes;
}

async function model(id: number, backend: Backend, url: string, name: string) {
  const key = `${backend}:${url}`;
  const cached = sessions.get(key);
  if (cached) return cached;
  const bytes = await load(id, url, name);
  const work = ort.InferenceSession.create(bytes, { executionProviders: [backend] });
  let session: ort.InferenceSession;
  try {
    session = backend === "webgpu" ? await deadline(work, 20000) : await work;
  } catch (e) {
    void work.then((s) => s.release()).catch(() => undefined);
    throw e;
  }
  sessions.set(key, session);
  return session;
}

async function pixels(blob: Blob, side: number, mean: number[], std: number[]) {
  const bitmap = await createImageBitmap(blob);
  const canvas = new OffscreenCanvas(side, side);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    bitmap.close();
    throw new Error("image reader unavailable");
  }
  const size = Math.max(bitmap.width, bitmap.height);
  const scale = side / size;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, side, side);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, Math.floor((size - bitmap.width) / 2) * scale,
    Math.floor((size - bitmap.height) / 2) * scale, bitmap.width * scale, bitmap.height * scale);
  bitmap.close();
  const rgba = ctx.getImageData(0, 0, side, side).data;
  const area = side * side;
  const out = new Float32Array(3 * area);
  for (let ch = 0; ch < 3; ch++) {
    for (let i = 0; i < area; i++) out[ch * area + i] = (rgba[i * 4 + ch] / 255 - mean[ch]) / std[ch];
  }
  return new ort.Tensor("float32", out, [1, 3, side, side]);
}

function dot(x: Float32Array, y: ArrayLike<number>, start = 0) {
  let score = 0;
  for (let j = 0; j < x.length; j++) score += x[j] * y[start + j];
  return score;
}

function argmax(scores: ArrayLike<number>, skip: number[] = []) {
  let best = -1;
  for (let i = 0; i < scores.length; i++) {
    if (!skip.includes(i) && (best === -1 || scores[i] > scores[best])) best = i;
  }
  return best;
}

async function title(req: Request, backend: Backend, attrs: number[], cfg: Language) {
  const s = await model(req.id, backend, `${language}/title.onnx`, "the title writer");
  const a = new ort.Tensor("int64", BigInt64Array.from(attrs, (v) => BigInt(v)), [1, attrs.length]);
  let token = 1;
  let state: ort.Tensor = new ort.Tensor("float32", new Float32Array(cfg.width), [1, 1, cfg.width]);
  const words: string[] = [];
  for (let i = 0; i < cfg.max_tokens; i++) {
    const next = await s.run({
      attrs: a, token: new ort.Tensor("int64", BigInt64Array.of(BigInt(token)), [1, 1]),
      state, first: new ort.Tensor("float32", Float32Array.of(i === 0 ? 1 : 0), [1, 1, 1]),
    });
    token = argmax(next.logits.data as Float32Array, [0, 1, 3]);
    state = next.next_state;
    if (token === 2) break;
    words.push(cfg.vocab[token]);
  }
  return words.join(" ");
}

function grounded(draft: string, cfg: Language, attrs: number[], fields: Result["fields"]) {
  const tokens = draft.toLowerCase().match(/[a-z0-9]+(?:'[a-z]+)?/g) ?? [];
  const used = new Set<number>();
  const words: string[] = [];
  const fallback = [3, 2, 1].map((i) => fields[i].value.toLowerCase()).join(" ");
  for (let i = 0; i < tokens.length;) {
    const match = cfg.lexicon.find(([phrase]) => phrase.every((word, j) => word === tokens[i + j]));
    if (!match) {
      i++;
      continue;
    }
    const [phrase, field, label] = match;
    if (attrs[field] !== label) return fallback;
    if (!used.has(field)) words.push(...phrase);
    used.add(field);
    i += phrase.length;
  }
  return used.size === 3 ? words.join(" ") : fallback;
}

async function infer(req: Request, backend: Backend): Promise<Result> {
  const { id, mode } = req;
  if (!metadata) {
    const [v, l, c] = await Promise.all([
      get(`${vision}/config.json`).then((r) => r.json() as Promise<Vision>),
      get(`${language}/config.json`).then((r) => r.json() as Promise<Language>),
      get(`${vision}/catalogue.f32`).then((r) => r.arrayBuffer()),
    ]);
    metadata = { vision: v, language: l, catalogue: new Float32Array(c) };
  }
  const { vision: cfg, language: vocab, catalogue } = metadata;
  const blob = typeof req.image === "string" ? await get(req.image).then((r) => r.blob()) : req.image;
  let x = features?.key === req.imageKey && features.backend === backend ? features.x : undefined;
  if (!x) {
    let input;
    try {
      input = await pixels(blob, 224, [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]);
    } catch {
      throw new Error("image-decode");
    }
    const s = await model(id, backend, `${clip}_${backend === "webgpu" ? "fp16" : "q4"}.onnx`, "the photo model");
    send({ id, kind: "progress", message: "looking at the photo" });
    const result = await s.run({ pixel_values: input });
    const raw = Float32Array.from(result.image_embeds.data as Float32Array);
    const norm = Math.sqrt(dot(raw, raw));
    if (!Number.isFinite(norm) || norm <= 0) throw new Error("empty photo embedding");
    x = raw.map((v) => v / norm);
    features = { key: req.imageKey, backend, x };
  }

  let logits: ArrayLike<number>;
  if (mode === "zero") {
    logits = cfg.weights.map((w) => 100 * dot(x, w));
  } else if (mode === "probe") {
    const s = await model(id, backend, `${vision}/probe.onnx`, "the catalogue labels");
    logits = (await s.run({ embedding: new ort.Tensor("float32", x, [1, x.length]) })).logits.data as Float32Array;
  } else {
    const s = await model(id, backend, `${vision}/mobile.onnx`, "the compact model");
    const input = await pixels(blob, 160, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    logits = (await s.run({ pixels: input })).logits.data as Float32Array;
  }

  const attrs: number[] = [];
  let offset = 0;
  const fields = cfg.labels.map((group, j) => {
    const row = group.map((_, i) => logits[offset + i] / cfg.temperature[mode][j]);
    offset += group.length;
    const best = argmax(row);
    attrs.push(best);
    const confidence = 1 / row.reduce((sum, v) => sum + Math.exp(v - row[best]), 0);
    return { name: cfg.fields[j], value: group[best], confidence };
  });
  const matches = Array.from({ length: catalogue.length / x.length }, (_, i) => ({
    i, score: dot(x, catalogue, i * x.length),
  })).sort((a, b) => b.score - a.score).slice(0, 4).map(({ i }) => i);
  send({ id, kind: "progress", message: "writing the title" });
  const generated = await title(req, backend, attrs, vocab);
  return { fields, title: grounded(generated, vocab, attrs, fields), matches, backend };
}

let queue: Request | undefined;
let running = false;

async function handle(req: Request) {
  const { id } = req;
  try {
    if (!req.forceWasm && !withoutGpu && await gpuAvailable()) {
      try {
        const result = await infer(req, "webgpu");
        send({ id, kind: "result", result });
        return;
      } catch (e) {
        if (e instanceof Error && e.message === "image-decode") throw e;
        withoutGpu = true;
        for (const [key, s] of sessions) {
          if (!key.startsWith("webgpu:")) continue;
          sessions.delete(key);
          void s.release().catch(() => undefined);
        }
        send({ id, kind: "progress", message: "switching to the browser’s cpu" });
      }
    }
    const result = await infer(req, "wasm");
    send({ id, kind: "result", result });
  } catch (e) {
    console.error(e);
    send({ id, kind: "error", message: e instanceof Error && e.message === "image-decode"
      ? "this photo could not be opened. try a jpeg, png or webp."
      : "the models could not start. check your connection and try again." });
  }
}

self.onmessage = async ({ data }: MessageEvent<Request>) => {
  queue = data;
  if (running) return;
  running = true;
  while (queue) {
    const next = queue;
    queue = undefined;
    await handle(next);
  }
  running = false;
};
