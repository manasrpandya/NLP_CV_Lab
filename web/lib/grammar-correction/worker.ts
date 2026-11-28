import {
  AutoModelForSeq2SeqLM,
  AutoModelForTokenClassification,
  AutoTokenizer,
  Tensor,
  env,
  type PreTrainedModel,
  type PreTrainedTokenizer,
  type ProgressInfo,
} from "@huggingface/transformers";
import { diff, words, type Edit, type Span } from "./edits";
import { models, type Backend, type Job, type Reply } from "./protocol";
import thresholds from "./thresholds.json";

env.allowLocalModels = false;
const wasm = env.backends.onnx.wasm;
if (wasm) wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

type Model = { tok: PreTrainedTokenizer; mdl: PreTrainedModel; backend: Backend };
type Part = { text: string; start: number };
type Detection = { marks: Span[]; flags: boolean[]; parts: Part[]; skipped: number };
type Payload<T = Reply> = T extends Reply ? Omit<T, "id" | "action"> : never;

const seg = new Intl.Segmenter("en", { granularity: "sentence" });
const loaded: Partial<Record<keyof typeof models, Model>> = {};
let last: { text: string; backend: Backend; output: Detection } | undefined;
let device: Backend | undefined;
let pending: Job | undefined;
let busy = false;

function send(job: Job, reply: Payload) {
  self.postMessage({ id: job.id, action: job.action, ...reply });
}

async function preferred(job: Job): Promise<Backend> {
  if (job.forceWasm || device === "wasm") return "wasm";
  if (device) return device;
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
    return (await gpu?.requestAdapter()) ? "webgpu" : "wasm";
  } catch {
    return "wasm";
  }
}

async function load(key: keyof typeof models, backend: Backend, job: Job) {
  const existing = loaded[key];
  if (existing?.backend === backend) return existing;
  await existing?.mdl.dispose();
  delete loaded[key];

  const model = key === "detector" ? "word checker" : "grammar model";
  send(job, { kind: "status", text: `loading the ${model}…` });
  const files = new Map<string, { loaded: number; total: number }>();
  const progress_callback = (p: ProgressInfo) => {
    if (p.status !== "progress" || !p.file.endsWith(".onnx")) return;
    files.set(p.file, { loaded: p.loaded, total: p.total });
    const entries = Array.from(files.values());
    const total = entries.reduce((a, f) => a + f.total, 0);
    const loaded = entries.reduce((a, f) => a + f.loaded, 0);
    if (total > 0) send(job, { kind: "download", model, pct: Math.round(100 * loaded / total), total });
  };
  const cls = key === "detector" ? AutoModelForTokenClassification : AutoModelForSeq2SeqLM;
  const tok = await AutoTokenizer.from_pretrained(models[key]);
  const mdl = await cls.from_pretrained(models[key], { device: backend, dtype: "q8", progress_callback });
  return (loaded[key] = { tok, mdl, backend });
}

function sentences(text: string): Part[] {
  return Array.from(seg.segment(text)).flatMap(({ segment, index }) => {
    const trimmed = segment.trim();
    return trimmed ? [{ text: trimmed, start: index + segment.indexOf(trimmed) }] : [];
  });
}

async function detect(job: Job, backend: Backend): Promise<Detection> {
  if (last?.text === job.text && last.backend === backend) return last.output;
  const { tok, mdl } = await load("detector", backend, job);
  send(job, { kind: "status", text: "checking your text…" });
  const marks: Span[] = [];
  const parts = sentences(job.text);
  const flags: boolean[] = [];
  let skipped = 0;
  const bos = tok.encode("", { add_special_tokens: true });
  for (const part of parts) {
    const ids = bos.slice(0, 1);
    const positions = words(part.text).flatMap((word) => {
      const next = tok.encode(word.text, { add_special_tokens: false });
      const i = ids.length;
      ids.push(...next);
      return next.length ? [{ word, i }] : [];
    });
    ids.push(...bos.slice(1));
    if (ids.length > 128) {
      flags.push(false);
      skipped++;
      continue;
    }
    const input = (values: number[]) => new Tensor("int64", BigInt64Array.from(values.map(BigInt)), [1, ids.length]);
    const input_ids = input(ids);
    const attention_mask = input(ids.map(() => 1));
    const token_type_ids = input(ids.map(() => 0));
    const { logits } = await mdl({ input_ids, attention_mask, token_type_ids });
    let max = 0;
    for (const { i, word } of positions) {
      const p = 1 / (1 + Math.exp(Number(logits.data[2 * i]) - Number(logits.data[2 * i + 1])));
      max = Math.max(p, max);
      if (p >= thresholds.token) marks.push({ start: part.start + word.start, end: part.start + word.end });
    }
    flags.push(max >= thresholds.gate);
    for (const t of [input_ids, attention_mask, token_type_ids, logits]) t.dispose();
  }
  const output = { marks, flags, parts, skipped };
  last = { text: job.text, backend, output };
  return output;
}

async function run(job: Job, backend: Backend) {
  if (job.action === "detect") {
    const res = await detect(job, backend);
    send(job, { kind: "detected", marks: res.marks, skipped: res.skipped, backend });
    return;
  }

  const detection = await detect(job, backend);
  const { marks, flags, parts: all, skipped: tooLong } = detection;
  send(job, { kind: "detected", marks, skipped: tooLong, backend });
  const gated = job.method === "gated";
  const parts = gated ? all.filter((_, i) => flags[i]) : all;
  const edits: Edit[] = [];
  let skipped = gated ? tooLong : 0;
  let sent = 0;
  if (parts.length) {
    const { tok, mdl } = await load("corrector", backend, job);
    for (const part of parts) {
      const prompt = `gec: ${part.text}`;
      if (tok.encode(prompt).length > 128) {
        skipped++;
        continue;
      }
      send(job, { kind: "status", text: `fixing sentence ${++sent} of ${parts.length}…` });
      const inputs = tok(prompt);
      const output = await mdl.generate({ ...inputs, max_length: 128, num_beams: 1, do_sample: false }) as Tensor;
      const [prediction] = tok.batch_decode(output, { skip_special_tokens: true });
      if (prediction.trim()) edits.push(...diff(part.text, prediction.trim(), part.start));
      output.dispose();
      for (const t of Object.values(inputs)) t.dispose();
    }
  }
  send(job, { kind: "corrected", edits, skipped, sent, backend });
}

async function drain() {
  busy = true;
  while (pending) {
    const job = pending;
    pending = undefined;
    device = await preferred(job);
    try {
      try {
        await run(job, device);
      } catch (error) {
        if (device === "wasm") throw error;
        device = "wasm";
        send(job, { kind: "status", text: "switching to the browser’s CPU backend…" });
        await run(job, device);
      }
    } catch {
      send(job, { kind: "error", text: "the model could not start or finish. check your connection and try again." });
    }
  }
  busy = false;
}

self.onmessage = ({ data }: MessageEvent<Job>) => {
  pending = data;
  if (!busy) void drain();
};
