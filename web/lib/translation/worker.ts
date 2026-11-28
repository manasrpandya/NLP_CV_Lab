import {
  AutoModelForSeq2SeqLM,
  AutoTokenizer,
  env,
  TextStreamer,
  type PreTrainedModel,
  type PreTrainedTokenizer,
  type Tensor,
} from "@huggingface/transformers";
import { alignment } from "./alignment";

const repo = "manasrpandya/en-hi-mt-onnx";
env.allowLocalModels = false;
const wasm = env.backends.onnx.wasm;
if (wasm) wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

type Backend = "webgpu" | "wasm";
type Generated = { sequences: Tensor; cross_attentions?: Tensor[][]; past_key_values?: { dispose(): void } };
let model: PreTrainedModel | undefined;
let tokenizer: PreTrainedTokenizer | undefined;
let vocab: Map<number, string>;
let backend: Backend | undefined;

async function load(id: number, device: Backend) {
  if (model && tokenizer && backend === device) return;
  await model?.dispose();
  model = undefined;
  backend = device;
  postMessage({ id, kind: "backend", backend });
  const [tok, mdl] = await Promise.all([
    AutoTokenizer.from_pretrained(repo),
    AutoModelForSeq2SeqLM.from_pretrained(repo, {
      device,
      dtype: "q8",
      progress_callback: (p) => {
        if (p.status === "progress" && p.file.endsWith(".onnx")) {
          postMessage({ id, kind: "download", pct: Math.round(p.progress), file: p.file });
        }
      },
    }),
  ]);
  tokenizer = tok;
  model = mdl;
  vocab = new Map(Array.from(tok.get_vocab(), ([token, index]) => [index, token]));
}

function row(t: Tensor) {
  const [, heads, steps, src] = t.dims;
  const a = Array.from({ length: src }, () => 0);
  for (let h = 0; h < heads; h++) {
    const off = (h * steps + steps - 1) * src;
    for (let i = 0; i < src; i++) a[i] += Number(t.data[off + i]) / heads;
  }
  return a;
}

async function translate(id: number, text: string, device: Backend) {
  await load(id, device);
  const tok = tokenizer!;
  const inputs = tok(text, { truncation: true, max_length: 128 });
  const streamer = new TextStreamer(tok, {
    skip_prompt: true,
    callback_function: (chunk) => postMessage({ id, kind: "chunk", chunk }),
  });
  postMessage({ id, kind: "running" });
  const out = (await model!.generate({
    ...inputs,
    num_beams: 1,
    max_new_tokens: 112,
    output_attentions: true,
    return_dict_in_generate: true,
    streamer,
  })) as Generated;
  const [src] = inputs.input_ids.tolist() as bigint[][];
  const [seq] = out.sequences.tolist() as bigint[][];
  const ignored = new Set([tok.pad_token_id, tok.eos_token_id, tok.bos_token_id]);
  const pieces = (ids: bigint[]) =>
    ids.map((t) => (ignored.has(Number(t)) ? null : vocab.get(Number(t)) ?? null));
  const weights = out.cross_attentions?.map((layers) => row(layers.at(-1)!));
  postMessage({
    id,
    kind: "result",
    text: tok.decode(seq, { skip_special_tokens: true }),
    alignment: weights ? alignment(pieces(src), pieces(seq.slice(1)), weights) : null,
    backend,
  });
  out.past_key_values?.dispose();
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

self.onmessage = async ({ data }: MessageEvent<{ id: number; text: string; forceWasm?: boolean }>) => {
  const { id, text, forceWasm } = data;
  const preferred = !forceWasm && backend !== "wasm" && (await hasGpu()) ? "webgpu" : "wasm";
  try {
    try {
      await translate(id, text, preferred);
    } catch (error) {
      if (preferred === "wasm") throw error;
      postMessage({ id, kind: "fallback" });
      await translate(id, text, "wasm");
    }
  } catch (error) {
    postMessage({ id, kind: "error", message: nice(error) });
  }
};
