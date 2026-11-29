import {
  AutoImageProcessor,
  AutoProcessor,
  AutoTokenizer,
  CLIPTextModelWithProjection,
  CLIPVisionModelWithProjection,
  env,
  RawImage,
  SmolVLMForConditionalGeneration,
  Tensor,
  type PreTrainedModel,
  type ProgressInfo,
} from "@huggingface/transformers";
import * as ort from "onnxruntime-web/webgpu";
import { side, type Ask, type Backend, type Reply } from "./protocol";

const clip = "Xenova/clip-vit-base-patch32";
const smol = "HuggingFaceTB/SmolVLM-256M-Instruct";
const clipRev = "6b7c523703ae26e39be4b03774966f8571c7f523";
const smolRev = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3";
const head = "https://huggingface.co/manasrpandya/vqa-clip-head-onnx/resolve/main";

env.allowLocalModels = false;
const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
if (env.backends.onnx.wasm) env.backends.onnx.wasm.numThreads = threads;
ort.env.wasm.numThreads = threads;
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/`;

function send(reply: Reply) {
  self.postMessage(reply);
}

let current = 0;
const cpuOnly = new Set<Ask["mode"]>();
let chain = Promise.resolve();
const progress = (id: number, text: string) => send({ id, kind: "progress", text });

function downloads(id: number) {
  const loaded = new Map<string, { loaded: number; total: number }>();
  return (p: ProgressInfo) => {
    if (p.status !== "progress" || !p.file.endsWith(".onnx")) return;
    loaded.set(p.file, p);
    const bytes = Array.from(loaded.values()).reduce((sum, part) => sum + part.loaded, 0);
    progress(id, `downloading model · ${Math.round(bytes / 1e6)} MB so far`);
  };
}

let clipProcessor: Awaited<ReturnType<typeof AutoImageProcessor.from_pretrained>>;
let tokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
let fastModel: {
  text: CLIPTextModelWithProjection;
  vision: CLIPVisionModelWithProjection;
  session: ort.InferenceSession;
  labels: string[];
  backend: Backend;
} | undefined;
let detailModel: {
  mdl: PreTrainedModel;
  proc: Awaited<ReturnType<typeof AutoProcessor.from_pretrained>>;
  backend: Backend;
} | undefined;

async function clearFast() {
  if (!fastModel) return;
  await Promise.all([fastModel.text.dispose(), fastModel.vision.dispose(), fastModel.session.release()]);
  fastModel = undefined;
  imageCache = undefined;
}

async function clearDetail() {
  await detailModel?.mdl.dispose();
  detailModel = undefined;
  detailCache = undefined;
}

async function loadFast(id: number, backend: Backend) {
  if (fastModel?.backend === backend) return fastModel;
  await clearFast();
  await clearDetail();
  const opts = { revision: clipRev, device: backend, dtype: "q8" as const, progress_callback: downloads(id) };
  progress(id, "opening the fast model");
  clipProcessor ??= await AutoImageProcessor.from_pretrained(clip, { revision: clipRev });
  tokenizer ??= await AutoTokenizer.from_pretrained(clip, { revision: clipRev });
  const text = await CLIPTextModelWithProjection.from_pretrained(clip, opts);
  let vision: CLIPVisionModelWithProjection | undefined;
  try {
    vision = await CLIPVisionModelWithProjection.from_pretrained(clip, opts);
    const [bin, vocab] = await Promise.all([fetch(`${head}/head.onnx`), fetch(`${head}/labels.json`)]);
    if (!bin.ok || !vocab.ok) throw new Error("head download failed");
    const labels: string[] = await vocab.json();
    const session = await ort.InferenceSession.create(await bin.arrayBuffer(), { executionProviders: [backend] });
    return fastModel = { text, vision, session, labels, backend };
  } catch (e) {
    await Promise.all([text.dispose(), vision?.dispose()]);
    throw e;
  }
}

async function loadDetailed(id: number, backend: Backend) {
  if (detailModel?.backend === backend) return detailModel;
  await clearFast();
  await clearDetail();
  progress(id, "opening the detailed model");
  const proc = await AutoProcessor.from_pretrained(smol, { revision: smolRev });
  const mdl = await SmolVLMForConditionalGeneration.from_pretrained(smol, {
    revision: smolRev,
    device: backend,
    dtype: { decoder_model_merged: "q4", vision_encoder: "q8", embed_tokens: "q8" },
    progress_callback: downloads(id),
  });
  return detailModel = { mdl, proc, backend };
}

function region(i: number, h: number, w: number) {
  const row = Math.floor(i / side);
  const col = i % side;
  return [Math.floor(row * h / side), Math.floor((row + 1) * h / side),
    Math.floor(col * w / side), Math.floor((col + 1) * w / side)];
}

function unitHeat(values: number[]) {
  const hi = Math.max(...values);
  return values.map((x) => hi > 1e-4 ? x / hi : 0);
}

let imageCache: { url: string; pixels: Tensor; embedding: Float32Array; masked?: Float32Array[] } | undefined;

async function predictFast(req: Ask, backend: Backend) {
  const m = await loadFast(req.id, backend);
  progress(req.id, "reading the picture and question");
  const start = performance.now();
  if (!imageCache || imageCache.url !== req.image) {
    const im = await RawImage.read(req.image);
    const { pixel_values: px } = await clipProcessor(im);
    const { image_embeds: emb } = await m.vision({ pixel_values: px });
    imageCache = { url: req.image, pixels: px, embedding: Float32Array.from(emb.data as Float32Array) };
    emb.dispose();
  }
  const { pixels, embedding } = imageCache;
  const { text_embeds: te } = await m.text(tokenizer(req.question, { truncation: true, max_length: 77 }));
  const text = new ort.Tensor("float32", Float32Array.from(te.data as Float32Array), [1, 512]);
  te.dispose();
  const logits = async (x: Float32Array) => {
    const out = await m.session.run({ image: new ort.Tensor("float32", x, [1, 512]), text });
    const values = Float32Array.from(out.logits.data as Float32Array);
    out.logits.dispose();
    return values;
  };
  const base = await logits(embedding);
  const idx = Array.from(base.keys()).sort((a, b) => base[b] - base[a]).slice(0, 4);
  const sum = base.reduce((s, x) => s + Math.exp(x - base[idx[0]]), 0);
  send({ id: req.id, kind: "answer", answer: m.labels[idx[0]], backend,
    ms: performance.now() - start,
    choices: idx.map((i) => ({ answer: m.labels[i], score: Math.exp(base[i] - base[idx[0]]) / sum })) });
  const [, channels, h, w] = pixels.dims;
  const masks = imageCache.masked ?? [];
  const raw = [];
  for (let i = 0; i < side * side && req.id === current; i++) {
    progress(req.id, `checking image region ${i + 1} of ${side * side}`);
    if (!masks[i]) {
      const [y0, y1, x0, x1] = region(i, h, w);
      const masked = Float32Array.from(pixels.data as Float32Array);
      for (let c = 0; c < channels; c++) {
        for (let y = y0; y < y1; y++) {
          const offset = (c * h + y) * w;
          masked.fill(0, offset + x0, offset + x1);
        }
      }
      const { image_embeds: emb } = await m.vision({ pixel_values: new Tensor("float32", masked, pixels.dims) });
      masks[i] = Float32Array.from(emb.data as Float32Array);
      emb.dispose();
    }
    const out = await logits(masks[i]);
    raw.push(Math.max(0, base[idx[0]] - out[idx[0]]));
  }
  imageCache.masked = masks;
  if (raw.length === side * side) send({ id: req.id, kind: "heat", cells: unitHeat(raw) });
  text.dispose();
}

let detailCache: { url: string; question: string; result: string; image: RawImage } | undefined;

async function predictDetailed(req: Ask, backend: Backend) {
  const { proc, mdl } = await loadDetailed(req.id, backend);
  const chat = [{ role: "user", content: [
    { type: "image" }, { type: "text", text: `Answer in a short phrase. ${req.question}` },
  ] }];
  const prompt = proc.apply_chat_template(chat, { add_generation_prompt: true, tokenize: false });
  const generate = async (image: RawImage) => {
    const input = await proc(prompt, [image], { do_image_splitting: false });
    const generated = await mdl.generate({ ...input, max_new_tokens: 16, do_sample: false }) as Tensor;
    return proc.batch_decode(generated.slice(null, [input.input_ids.dims[1], null]),
      { skip_special_tokens: true })[0].trim();
  };
  if (!req.explain || detailCache?.url !== req.image || detailCache.question !== req.question) {
    progress(req.id, "writing an answer");
    const start = performance.now();
    const source = (await RawImage.read(req.image)).rgb();
    const ratio = Math.min(1, 512 / Math.max(source.width, source.height));
    const image = ratio === 1 ? source
      : await source.resize(Math.max(1, Math.round(source.width * ratio)), Math.max(1, Math.round(source.height * ratio)));
    const result = await generate(image);
    if (!result) throw new Error("empty generated answer");
    detailCache = { url: req.image, question: req.question, result, image };
    send({ id: req.id, kind: "answer", answer: result, choices: [], backend, ms: performance.now() - start });
  }
  if (!req.explain) return;
  const { image, result } = detailCache;
  const { width: w, height: h } = image;
  const cells = [];
  const plain = (answer: string) => answer.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
  for (let i = 0; i < side * side && req.id === current; i++) {
    progress(req.id, `checking image region ${i + 1} of ${side * side}`);
    const [y0, y1, x0, x1] = region(i, h, w);
    const masked = Uint8ClampedArray.from(image.data);
    for (let y = y0; y < y1; y++) masked.fill(128, 3 * (y * w + x0), 3 * (y * w + x1));
    const shifted = await generate(new RawImage(masked, w, h, 3));
    cells.push(Number(plain(shifted) !== plain(result)));
  }
  if (cells.length === side * side) send({ id: req.id, kind: "heat", cells });
}

async function handle(req: Ask) {
  if (req.id !== current) return;
  let backend: Backend = "wasm";
  if (!req.wasm && !cpuOnly.has(req.mode)) {
    try {
      const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
      if (gpu && await Promise.race([gpu.requestAdapter(), new Promise((resolve) => setTimeout(resolve, 2000))])) {
        backend = "webgpu";
      }
    } catch {
      // the CPU backend also works without a GPU adapter
    }
  }
  const run = req.mode === "fast" ? predictFast : predictDetailed;
  try {
    try {
      await run(req, backend);
    } catch (e) {
      if (backend !== "webgpu") throw e;
      cpuOnly.add(req.mode);
      progress(req.id, "switching to the CPU");
      await run(req, "wasm");
    }
    send({ id: req.id, kind: "done" });
  } catch (e) {
    console.warn("vqa", e);
    send({ id: req.id, kind: "error", message: req.explain
      ? "the image map could not finish. try again with a smaller image."
      : "the model could not answer. check your connection and try again with a smaller image." });
  }
}

self.onmessage = ({ data }: MessageEvent<Ask | { id: number; cancel: true }>) => {
  current = data.id;
  if ("cancel" in data) return;
  chain = chain.then(() => handle(data));
};
