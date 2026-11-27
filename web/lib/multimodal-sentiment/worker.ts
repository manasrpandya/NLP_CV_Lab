import { AutoProcessor, AutoTokenizer, env, RawImage, type Tensor } from "@huggingface/transformers";
import * as ort from "onnxruntime-web/webgpu";

import type { Prediction, Reply, Request } from "./types";

const clip = "Xenova/clip-vit-base-patch32";
const clipRev = "6b7c523703ae26e39be4b03774966f8571c7f523";
const tweet = "Xenova/twitter-roberta-base-sentiment-latest";
const tweetRev = "f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445";
const hub = "https://huggingface.co";
const headUrl = `${hub}/manasrpandya/mvsa-fusion-onnx/resolve/f91ef71385b8f759bfc1f3e56deee0bcbfe6f37e/fusion.onnx`;
const models = [
  { key: "image", base: `${hub}/${clip}/resolve/${clipRev}/onnx/vision_model`, label: "photo model" },
  { key: "caption", base: `${hub}/${clip}/resolve/${clipRev}/onnx/text_model`, label: "caption context model" },
  { key: "tweet", base: `${hub}/${tweet}/resolve/${tweetRev}/onnx/model`, label: "caption sentiment model" },
] as const;

env.allowLocalModels = false;
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

type Backend = Prediction["backend"];
type Key = (typeof models)[number]["key"] | "head";
type Bundle = Awaited<ReturnType<typeof init>>;
let bundle: Bundle | undefined;
let noGpu = false;

function reply(value: Reply) {
  self.postMessage(value);
}

async function deadline<T>(work: Promise<T>, ms: number) {
  let timeout: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      work,
      new Promise<never>((_, reject) => {
        timeout = setTimeout(() => reject(new Error("gpu did not respond")), ms);
      }),
    ]);
  } finally {
    clearTimeout(timeout);
  }
}

async function cachedModel(id: number, url: string, label: string) {
  const message = `loading the ${label}`;
  reply({ id, type: "progress", message });
  const cache = await caches.open("mvsa-encoders-v1").catch(() => undefined);
  const hit = await cache?.match(url).catch(() => undefined);
  if (hit) return new Uint8Array(await hit.arrayBuffer());

  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load the ${label} (${response.status})`);
  if (cache) void cache.put(url, response.clone()).catch(() => {});
  const size = Number(response.headers.get("content-length"));
  if (!response.body || !size || response.headers.get("content-encoding")) {
    return new Uint8Array(await response.arrayBuffer());
  }
  const reader = response.body.getReader();
  const bytes = new Uint8Array(size);
  let loaded = 0;
  let last = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    bytes.set(value, loaded);
    loaded += value.length;
    if (loaded === size || loaded - last >= 500_000) {
      reply({ id, type: "progress", message, loaded, total: size });
      last = loaded;
    }
  }
  if (loaded !== size) throw new Error(`short download for the ${label}`);
  return bytes;
}

async function init(id: number, backend: Backend) {
  if (backend === "webgpu") {
    type Adapter = { features: { has(name: string): boolean } };
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<Adapter | null> } }).gpu;
    const adapter = gpu && await deadline(gpu.requestAdapter(), 3000);
    if (!adapter?.features.has("shader-f16")) throw new Error("gpu unavailable");
  }
  const [clipTok, tweetTok, proc] = await Promise.all([
    AutoTokenizer.from_pretrained(clip, { revision: clipRev }),
    AutoTokenizer.from_pretrained(tweet, { revision: tweetRev }),
    AutoProcessor.from_pretrained(clip, { revision: clipRev }),
  ]);
  const suffix = backend === "webgpu" ? "fp16" : "quantized";
  const sessions = new Map<Key, ort.InferenceSession>();
  try {
    for (const m of models) {
      const bytes = await cachedModel(id, `${m.base}_${suffix}.onnx`, m.label);
      const s = ort.InferenceSession.create(bytes, { executionProviders: [backend] });
      sessions.set(m.key, backend === "webgpu" ? await deadline(s, 20000) : await s);
    }
    const head = await cachedModel(id, headUrl, "combined model");
    const s = ort.InferenceSession.create(head, { executionProviders: [backend] });
    sessions.set("head", backend === "webgpu" ? await deadline(s, 20000) : await s);
    return { sessions, clipTok, tweetTok, proc, backend,
      imageCache: undefined as { key: Request["image"]; values: Float32Array } | undefined };
  } catch (err) {
    release(sessions);
    throw err;
  }
}

function release(sessions: Map<Key, ort.InferenceSession>) {
  for (const session of sessions.values()) void session.release().catch(() => {});
}

function normal(data: ArrayLike<number>) {
  const x = Float32Array.from(data);
  const n = Math.hypot(...x);
  if (!n || !Number.isFinite(n)) throw new Error("invalid model features");
  return x.map((v) => v / n);
}

function probabilities(data: ArrayLike<number>) {
  const x = Array.from(data);
  const max = Math.max(...x);
  const z = x.map((v) => Math.exp(v - max));
  const total = z.reduce((sum, a) => sum + a, 0);
  if (!Number.isFinite(total)) throw new Error("invalid sentiment scores");
  return z.map((v) => v / total);
}

function tweetText(text: string) {
  return text.replace(/(^|\s)@\S+/g, "$1@user").replace(/https?\S+/g, "http");
}

async function photoFeatures(m: Bundle, key: Request["image"]) {
  const blob = typeof key === "string" ? await (await fetch(key)).blob() : key;
  const bitmap = await createImageBitmap(blob);
  try {
    const scale = Math.min(1, 1024 / Math.min(bitmap.width, bitmap.height),
      2048 / Math.max(bitmap.width, bitmap.height));
    const canvas = new OffscreenCanvas(
      Math.max(1, Math.round(bitmap.width * scale)), Math.max(1, Math.round(bitmap.height * scale)),
    );
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("image decoder unavailable");
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const { pixel_values: pixels } = await m.proc(RawImage.fromCanvas(canvas));
    const p = new ort.Tensor("float32", pixels.data as Float32Array, pixels.dims);
    const out = await m.sessions.get("image")!.run({ pixel_values: p }, ["image_embeds"]);
    return normal(out.image_embeds.data as Float32Array);
  } finally {
    bitmap.close();
  }
}

async function textFeatures(
  session: ort.InferenceSession, encoding: { input_ids: Tensor; attention_mask: Tensor }, name: string,
) {
  const out = await session.run(Object.fromEntries(session.inputNames.map((key) => {
    const t = encoding[key as keyof typeof encoding];
    return [key, new ort.Tensor("int64", t.data as BigInt64Array, t.dims)];
  })), [name]);
  return out[name].data as Float32Array;
}

async function infer(req: Request, m: Bundle): Promise<Prediction> {
  const text = req.caption.trim().replace(/\s+/g, " ");
  reply({ id: req.id, type: "progress", message: "reading the caption and photo" });

  if (!m.imageCache || m.imageCache.key !== req.image) {
    m.imageCache = { key: req.image, values: await photoFeatures(m, req.image) };
  }
  const caption = normal(await textFeatures(m.sessions.get("caption")!, m.clipTok(text, {
    truncation: true, max_length: 77,
  }), "text_embeds"));
  const tweet = await textFeatures(m.sessions.get("tweet")!, m.tweetTok(tweetText(text), {
    truncation: true, max_length: 128,
  }), "logits");
  const out = await m.sessions.get("head")!.run({
    caption: new ort.Tensor("float32", caption, [1, 512]),
    image: new ort.Tensor("float32", m.imageCache.values, [1, 512]),
    tweet: new ort.Tensor("float32", tweet, [1, 3]),
  });
  return {
    scores: {
      "caption only": probabilities(out.text.data as Float32Array),
      "photo only": probabilities(out.visual.data as Float32Array),
      combined: probabilities(out.fused.data as Float32Array),
    },
    textWeight: Number(out.text_weight.data[0]),
    backend: m.backend,
  };
}

async function run(req: Request) {
  if (!req.forceWasm && !noGpu) {
    try {
      bundle ??= await init(req.id, "webgpu");
      return await deadline(infer(req, bundle), 20000);
    } catch {
      noGpu = true;
      if (bundle) release(bundle.sessions);
      bundle = undefined;
      reply({ id: req.id, type: "progress", message: "switching to the cpu" });
    }
  }
  bundle ??= await init(req.id, "wasm");
  return infer(req, bundle);
}

self.onmessage = async (event: MessageEvent<Request>) => {
  const req = event.data;
  try {
    reply({ id: req.id, type: "out", prediction: await run(req) });
  } catch (err) {
    console.warn("sentiment inference failed", err);
    reply({ id: req.id, type: "error", message: err instanceof Error ? err.message : String(err) });
  }
};
