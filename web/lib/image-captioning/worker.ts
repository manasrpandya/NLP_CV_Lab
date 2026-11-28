import {
  AutoProcessor, AutoTokenizer, RawImage, Tensor, VisionEncoderDecoderModel,
  type ProgressInfo,
} from "@huggingface/transformers";

import type { Reply, Request, Word } from "./protocol";

const repo = "manasrpandya/flickr-cap-onnx";
type Backend = "wasm" | "webgpu";
type OrtTensor = Tensor["ort_tensor"];
type Session = { run: (input: Record<string, OrtTensor>) => Promise<Record<string, OrtTensor>> };
type Loaded = {
  model: VisionEncoderDecoderModel;
  tokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
  processor: Awaited<ReturnType<typeof AutoProcessor.from_pretrained>>;
  backend: Backend;
};

let latest: Request;
let queue = Promise.resolve();
let loaded: Loaded | undefined;

function post(msg: Reply) {
  if (msg.id === latest.id) self.postMessage(msg);
}

function progress(p: ProgressInfo) {
  if (p.status === "progress_total" || p.status === "progress") {
    post({ id: latest.id, type: "loading", pct: Math.round(p.progress), mb: p.total / 1e6 });
  }
}

async function load(backend: Backend) {
  if (loaded?.backend === backend) return loaded;
  if (loaded) await loaded.model.dispose();
  loaded = undefined;
  const [tokenizer, processor, model] = await Promise.all([
    AutoTokenizer.from_pretrained(repo),
    AutoProcessor.from_pretrained(repo),
    VisionEncoderDecoderModel.from_pretrained(repo, { device: backend, dtype: "fp32", progress_callback: progress }),
  ]);
  loaded = { tokenizer, processor, model, backend };
  return loaded;
}

function pick(logits: Float32Array, sample: boolean, temperature: number, topP: number,
              step: number, banned: Set<number>, skip = 0) {
  const candidates = Array.from(logits, (score, id) => ({ score, id }))
    .filter(({ id }) => !banned.has(id) && (id >= 4 || (id === 2 && step >= 2)))
    .sort((a, b) => b.score - a.score);
  if (!sample) return candidates[skip].id;
  const max = candidates[0].score;
  const weights = candidates.map(({ score }) => Math.exp((score - max) / temperature));
  const cutoff = weights.reduce((a, b) => a + b, 0) * topP;
  let end = 0;
  let mass = 0;
  while (end < weights.length && mass < cutoff) mass += weights[end++];
  let r = Math.random() * mass;
  for (let i = 0; i < end; i++) {
    r -= weights[i];
    if (r <= 0) return candidates[i].id;
  }
  return candidates[end - 1].id;
}

async function caption(req: Request, mdl: Loaded, x: OrtTensor, sample: boolean,
                       opt: { alternative?: boolean; firstRank?: number; onWord?: (word: Word) => void } = {}) {
  const session: Session = mdl.model.sessions.decoder_model_merged;
  const tokens = [1];
  const words: Word[] = [];
  const temp = req.mode === "creative" ? 0.85 : 0.75;
  const topP = opt.alternative ? 0.96 : 0.9;
  for (let i = 0; i < 22 && req.id === latest.id; i++) {
    const input = new Tensor("int64", tokens.map(BigInt), [1, tokens.length]);
    const { logits, cross_attention: attention } = await session.run({
      input_ids: input.ort_tensor, encoder_hidden_states: x,
    });
    const scores = (logits.data as Float32Array).subarray(i * logits.dims[2]);
    const banned = new Set<number>();
    const [a, b] = tokens.slice(-2);
    for (let j = 0; j < tokens.length - 2; j++) {
      if (tokens[j] === a && tokens[j + 1] === b) banned.add(tokens[j + 2]);
    }
    const rank = i === 0 ? opt.firstRank : undefined;
    const token = pick(scores, rank === undefined && sample, temp, topP, i, banned, rank);
    const heat = Array.from((attention.data as Float32Array).subarray(i * attention.dims[2]));
    input.dispose();
    logits.dispose();
    attention.dispose();
    if (token === 2) break;
    const text = mdl.tokenizer.decode([token], { skip_special_tokens: true });
    const word = { text, heat };
    tokens.push(token);
    words.push(word);
    opt.onWord?.(word);
  }
  return words;
}

function key(words: Word[]) {
  return words.map(({ text }) => text).join(" ");
}

async function run(req: Request, backend: Backend) {
  post({ id: req.id, type: "loading" });
  const mdl = await load(backend);
  if (req.id !== latest.id) return;
  post({ id: req.id, type: "encoding" });
  const response = await fetch(req.image);
  if (!response.ok) throw new Error("could not open the photo");
  const im = await RawImage.fromBlob(await response.blob());
  const { pixel_values } = await mdl.processor(im);
  const encoder: Session = mdl.model.sessions.model;
  const { last_hidden_state: x } = await encoder.run({ pixel_values: pixel_values.ort_tensor });
  pixel_values.dispose();
  try {
    const main = await caption(req, mdl, x, req.mode === "creative", {
      onWord: (word) => post({ id: req.id, type: "word", word }),
    });
    const seen = new Set([key(main)]);
    const alternatives = [];
    for (let i = 0; i < 8 && alternatives.length < 3 && req.id === latest.id; i++) {
      const alt = await caption(req, mdl, x, true, {
        alternative: true, firstRank: i < 4 ? undefined : i - 4,
      });
      const text = key(alt);
      if (text && !seen.has(text)) {
        alternatives.push(alt);
        seen.add(text);
      }
    }
    post({ id: req.id, type: "done", alternatives, backend });
  } finally {
    x.dispose();
  }
}


// chrome exposes navigator.gpu even when there's no usable adapter, so ask for one first
let gpu: Promise<boolean> | null = null;
const hasGpu = () =>
  (gpu ??= (async () => {
    try {
      return !!(await (navigator as unknown as { gpu?: { requestAdapter(): Promise<unknown> } }).gpu?.requestAdapter());
    } catch {
      return false;
    }
  })());

const nice = (e: unknown) => {
  const m = e instanceof Error ? e.message : String(e);
  return /backend|webgpu|adapter/i.test(m)
    ? "your browser couldn't start the model. try reloading the page, or another browser."
    : m;
};

async function solve(req: Request) {
  if (req.id !== latest.id) return;
  try {
    if (!req.wasm && (await hasGpu())) {
      try {
        await run(req, "webgpu");
        return;
      } catch {
        if (req.id !== latest.id) return;
      }
    }
    await run(req, "wasm");
  } catch (err) {
    post({ id: req.id, type: "error", message: nice(err) });
  }
}

self.onmessage = ({ data }: MessageEvent<Request>) => {
  latest = data;
  queue = queue.then(() => solve(data));
};
