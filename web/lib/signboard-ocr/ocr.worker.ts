import * as ort from "onnxruntime-web/webgpu";
import alphabet from "./alphabet.json";
import { components, ctc, layout, length, words } from "./geometry";
import { gpuDeadline, preferredBackend, type Backend, type Quad, type Request } from "./types";

const repos = {
  det: ["PP-OCRv5_mobile_det", "e6f4fa85f00e168c862bc462aebca69eef9b3d3d"],
  en: ["en_PP-OCRv5_mobile_rec", "3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b"],
  hi: ["devanagari_PP-OCRv5_mobile_rec", "251aec19e36739540d35e2cc943f6aa7503b98e5"],
};
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
ort.env.logLevel = "error";

let backend: Backend | undefined;
const sessions = new Map<string, ort.InferenceSession>();
const progress = (id: number, message: string) => postMessage({ id, kind: "progress", message });

async function load(key: keyof typeof repos, device: Backend, id: number) {
  const cached = sessions.get(key);
  if (cached) return cached;
  const [repo, revision] = repos[key];
  progress(id, key === "det" ? "downloading the text finder" : "downloading the text reader");
  const url = `https://huggingface.co/PaddlePaddle/${repo}_onnx/resolve/${revision}/inference.onnx`;
  const res = await fetch(url, { signal: AbortSignal.timeout(60000) });
  if (!res.ok) throw new Error("could not download OCR model");
  const buf = await res.arrayBuffer();
  const job = ort.InferenceSession.create(buf, { executionProviders: [device], logSeverityLevel: 3 });
  const mdl = device === "webgpu" ? await gpuDeadline(job) : await job;
  sessions.set(key, mdl);
  return mdl;
}

async function run(mdl: ort.InferenceSession, x: Float32Array, w: number, h: number, device: Backend) {
  const input = new ort.Tensor("float32", x, [1, 3, h, w]);
  const job = mdl.run({ [mdl.inputNames[0]]: input });
  const out = device === "webgpu" ? await gpuDeadline(job) : await job;
  return out[mdl.outputNames[0]];
}

function context(w: number, h: number) {
  const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("could not open image canvas");
  return ctx;
}

function detectInput(image: ImageBitmap) {
  const scale = Math.min(1, 960 / Math.max(image.width, image.height));
  const [w, h] = [image.width, image.height].map((v) => Math.max(32, Math.round(v * scale / 32) * 32));
  const ctx = context(w, h);
  ctx.drawImage(image, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const n = w * h, out = new Float32Array(3 * n);
  const mean = [0.485, 0.456, 0.406], sd = [0.229, 0.224, 0.225];
  for (let k = 0; k < 3; k++) {
    for (let i = 0; i < n; i++) out[k * n + i] = (rgba[4 * i + 2 - k] / 255 - mean[k]) / sd[k];
  }
  return { w, h, out };
}

function recogniseInput(image: ImageData, quad: Quad) {
  const [a, b, c, d] = quad;
  const tall = length(a, d) > 1.5 * length(a, b);
  const [p, q, r, s] = tall ? [b, c, d, a] : quad;
  const w = Math.max(1, Math.min(960, Math.ceil(48 * length(p, q) / Math.max(1, length(p, s)))));
  const full = Math.max(320, Math.ceil(w / 16) * 16);
  const { width, height, data } = image;
  const x = new Float32Array(3 * 48 * full);
  for (let j = 0; j < 48; j++) {
    const v = (j + 0.5) / 48;
    for (let i = 0; i < w; i++) {
      const u = (i + 0.5) / w;
      const sx = Math.max(0, Math.min(width - 1, (1 - v) * ((1 - u) * p[0] + u * q[0]) + v * ((1 - u) * s[0] + u * r[0])));
      const sy = Math.max(0, Math.min(height - 1, (1 - v) * ((1 - u) * p[1] + u * q[1]) + v * ((1 - u) * s[1] + u * r[1])));
      const l = Math.floor(sx), t = Math.floor(sy);
      const dx = sx - l, dy = sy - t;
      const offsets = [t * width + l, t * width + Math.min(l + 1, width - 1),
        Math.min(t + 1, height - 1) * width + l, Math.min(t + 1, height - 1) * width + Math.min(l + 1, width - 1)];
      for (let k = 0; k < 3; k++) {
        const [tl, tr, bl, br] = offsets.map((off) => data[4 * off + 2 - k]);
        x[(k * 48 + j) * full + i] = ((tl * (1 - dx) + tr * dx) * (1 - dy) + (bl * (1 - dx) + br * dx) * dy) / 127.5 - 1;
      }
    }
  }
  return { x, w, full };
}

async function scan(req: Request, image: ImageBitmap, device: Backend) {
  if (backend !== device) {
    const old = [...sessions.values()];
    sessions.clear();
    backend = device;
    for (const mdl of old) void mdl.release().catch(() => undefined);
  }
  const det = await load("det", device, req.id);
  progress(req.id, "finding text on the sign");
  const { w, h, out } = detectInput(image);
  const mask = await run(det, out, w, h, device);
  const [, , mh, mw] = mask.dims;
  const { width, height } = image;
  const quads = components(mask.data as Float32Array, mw, mh, width, height);
  mask.dispose();
  const found = [];
  if (quads.length) {
    const rec = await load(req.lang, device, req.id);
    const ctx = context(width, height);
    ctx.drawImage(image, 0, 0);
    const pixels = ctx.getImageData(0, 0, width, height);
    const active = quads.slice(0, 150);
    for (const [i, quad] of active.entries()) {
      progress(req.id, `reading region ${i + 1} of ${active.length}`);
      const { x, w, full } = recogniseInput(pixels, quad);
      const logits = await run(rec, x, full, 48, device);
      const steps = logits.dims[1];
      const chars = ctc(logits.data as Float32Array, steps, alphabet[req.lang]);
      found.push(...words(quad, chars, Math.max(1, steps * w / full)));
      logits.dispose();
    }
  }
  return { width, height, words: found, lines: layout(found), backend: device };
}

self.onmessage = async ({ data: req }: MessageEvent<Request>) => {
  let image: ImageBitmap | undefined;
  try {
    image = await createImageBitmap(req.blob);
    const scale = 1600 / Math.max(image.width, image.height);
    if (scale < 1) {
      const resized = await createImageBitmap(image, {
        resizeWidth: Math.max(1, Math.round(image.width * scale)),
        resizeHeight: Math.max(1, Math.round(image.height * scale)),
      });
      image.close();
      image = resized;
    }
    const preferred = await preferredBackend(req.forceWasm || backend === "wasm");
    let result;
    try {
      result = await scan(req, image, preferred);
    } catch (error) {
      if (preferred === "wasm") throw error;
      progress(req.id, "switching to the cpu");
      result = await scan(req, image, "wasm");
    }
    postMessage({ id: req.id, kind: "result", result });
  } catch (error) {
    console.error(error);
    postMessage({ id: req.id, kind: "error", message: "the text reader couldn’t open this image or start its model. try a sample or retry the download." });
  } finally {
    image?.close();
  }
};
