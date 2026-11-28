// runs the distilled squad2 reader (and the small search model for long texts) off the main thread
import {
  AutoModelForQuestionAnswering,
  AutoTokenizer,
  env,
  pipeline,
  Tensor,
  type FeatureExtractionPipeline,
  type PreTrainedModel,
  type PreTrainedTokenizer,
  type ProgressInfo,
} from "@huggingface/transformers";
import * as qa from "./qa";

const repo = "manasrpandya/squad2-qa-onnx";
const encRepo = "Xenova/all-MiniLM-L6-v2";
env.allowLocalModels = false;

let tok: PreTrainedTokenizer | null = null;
let mdl: PreTrainedModel | null = null;
let enc: FeatureExtractionPipeline | null = null;
let backend = "";
let pad = 1;
let calib: { one: qa.cal; doc: qa.cal & { method: "bm25" | "dense" | "hybrid"; k: number } } | null = null;

// some webgpu stacks never return from run(), so the first gpu call gets a deadline
const timed = <T,>(p: Promise<T>, ms: number) =>
  Promise.race([p, new Promise<never>((_, no) => setTimeout(() => no(new Error("timeout")), ms))]);

// chrome exposes navigator.gpu without a usable adapter, and the gpu model is fp16, so check for both
// before downloading it
async function hasGpu() {
  try {
    type adapter = { features: { has: (f: string) => boolean } };
    const g = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<adapter | null> } }).gpu;
    return !!(await g?.requestAdapter())?.features.has("shader-f16");
  } catch {
    return false;
  }
}

const prog = (what: string) => (p: ProgressInfo) => {
  if (p.status === "progress_total") postMessage({ type: "progress", what, loaded: p.loaded, total: p.total });
};

const fwd: qa.fwd = async (ids, padId) => {
  const b = ids.length;
  const n = Math.max(...ids.map((x) => x.length));
  const ii = new BigInt64Array(b * n).fill(BigInt(padId));
  const am = new BigInt64Array(b * n);
  ids.forEach((x, i) =>
    x.forEach((v, j) => {
      ii[i * n + j] = BigInt(v);
      am[i * n + j] = BigInt(1);
    }),
  );
  const out = await mdl!({ input_ids: new Tensor("int64", ii, [b, n]), attention_mask: new Tensor("int64", am, [b, n]) });
  const s = out.start_logits.data as Float32Array;
  const e = out.end_logits.data as Float32Array;
  return ids.map((x, i) => ({ start: s.slice(i * n, i * n + x.length), end: e.slice(i * n, i * n + x.length) }));
};

async function load(forceWasm: boolean) {
  const r = await fetch(`https://huggingface.co/${repo}/resolve/main/calib.json`);
  if (!r.ok) throw new Error(`fetch calib.json ${r.status}`);
  calib = await r.json();
  tok = await AutoTokenizer.from_pretrained(repo);
  pad = tok.convert_tokens_to_ids(["<pad>"])[0];
  if (!forceWasm && (await hasGpu())) {
    try {
      mdl = await AutoModelForQuestionAnswering.from_pretrained(repo, { device: "webgpu", dtype: "fp16", progress_callback: prog("reader") });
      // warm up on a full window, this also compiles the shaders
      await timed(fwd([Array.from({ length: qa.maxLen }, () => 5)], pad), 20000);
      backend = "webgpu / fp16";
      return;
    } catch (e) {
      console.warn("webgpu failed, falling back to wasm", e);
    }
  }
  mdl = await AutoModelForQuestionAnswering.from_pretrained(repo, { device: "wasm", dtype: "q8", progress_callback: prog("reader") });
  backend = "wasm / int8";
}

const rd = (q: string, ctx: string) => qa.read(tok as unknown as qa.tk, fwd, pad, q, ctx);

// ---- long texts ----
type idx = { text: string; ch: qa.chunk[]; bm: qa.bm25; emb: number[][] | null };
let doc: idx | null = null;

async function embed(xs: string[], what: string) {
  if (!enc) {
    enc = (await pipeline("feature-extraction", encRepo, { device: "wasm", dtype: "q8", progress_callback: prog(what) })) as FeatureExtractionPipeline;
  }
  const out: number[][] = [];
  for (let i = 0; i < xs.length; i += 16) {
    const t = await enc(xs.slice(i, i + 16), { pooling: "mean", normalize: true });
    out.push(...(t.tolist() as number[][]));
    postMessage({ type: "index", done: Math.min(i + 16, xs.length), total: xs.length });
  }
  return out;
}

async function index(text: string, method: string) {
  if (!doc || doc.text !== text) {
    const ch = qa.chunks(text);
    doc = { text, ch, bm: new qa.bm25(ch.map((c) => c.t)), emb: null };
  }
  if (method !== "bm25" && !doc.emb) doc.emb = await embed(doc.ch.map((c) => c.t), "search");
  return doc;
}

const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);

async function askDoc(q: string, text: string) {
  const c = calib!.doc;
  const d = await index(text, c.method);
  const sb = d.bm.score(q);
  let sc = sb;
  if (c.method !== "bm25") {
    const qe = (await embed([q], "search"))[0];
    const sd = d.emb!.map((e) => dot(e, qe));
    sc = c.method === "dense" ? sd : qa.fuse(sb, sd);
  }
  const top = qa.rank(sc, c.k);
  const reads: { i: number; r: qa.res }[] = [];
  for (const i of top) reads.push({ i, r: await rd(q, d.ch[i].t) });
  const best = reads.reduce((m, x) => (qa.diff(x.r) > qa.diff(m.r) ? x : m));
  const v = qa.verdict(best.r, c);
  // spans from every retrieved chunk in document coordinates, best first by span-vs-null score
  const all = reads
    .flatMap(({ i, r }) => r.nb.map((s) => ({ t: s.t, s: s.s - r.nul, a: d.ch[i].a + s.a, b: d.ch[i].a + s.b })))
    .sort((x, y) => y.s - x.s);
  const ans = best.r.best ? { t: best.r.best.t, a: d.ch[best.i].a + best.r.best.a, b: d.ch[best.i].a + best.r.best.b } : null;
  const others: typeof all = [];
  for (const x of all) {
    if (ans && x.a < ans.b && ans.a < x.b) continue;
    if (others.some((o) => x.a < o.b && o.a < x.b)) continue;
    others.push(x);
    if (others.length >= 3) break;
  }
  return {
    mode: "doc",
    ...v,
    word: qa.words(v.conf, v.found),
    answer: ans,
    alts: others.map((x) => ({ t: x.t, a: x.a, b: x.b })),
    chunks: reads.map(({ i, r }, rank) => ({
      rank: rank + 1,
      a: d.ch[i].a,
      b: d.ch[i].b,
      d: qa.diff(r),
      ans: r.best?.t ?? "",
      used: i === best.i,
    })),
    nchunks: d.ch.length,
  };
}

async function askOne(q: string, text: string) {
  const r = await rd(q, text);
  const v = qa.verdict(r, calib!.one);
  return {
    mode: "one",
    ...v,
    word: qa.words(v.conf, v.found),
    answer: r.best ? { t: r.best.t, a: r.best.a, b: r.best.b } : null,
    alts: qa.alts(r).map((x) => ({ t: x.t, a: x.a, b: x.b })),
  };
}

// raw backend errors mean nothing to a visitor, keep them in the console only
function nice(e: unknown) {
  console.warn(e);
  const m = String(e);
  if (/fetch|network|load failed|404|401/i.test(m)) return "the model couldn't be downloaded. check your connection and reload the page.";
  if (/memory|allocation/i.test(m)) return "your browser ran out of memory. close a few tabs, or try a shorter text.";
  return "your browser couldn't run the model. try reloading the page, or another browser.";
}

const ask = (m: { q: string; text: string; mode: string }) => (m.mode === "doc" ? askDoc(m.q, m.text) : askOne(m.q, m.text));

self.onmessage = async (e: MessageEvent) => {
  const m = e.data;
  try {
    if (m.type === "load") {
      await load(!!m.wasm);
      postMessage({ type: "ready", backend });
    } else if (m.type === "ask") {
      const t0 = performance.now();
      let out;
      try {
        out = await ask(m);
      } catch (err) {
        if (!backend.startsWith("webgpu")) throw err;
        console.warn("webgpu failed mid-run, switching to wasm", err);
        await load(true);
        postMessage({ type: "ready", backend });
        out = await ask(m);
      }
      postMessage({ type: "answer", id: m.id, ms: performance.now() - t0, ...out });
    }
  } catch (err) {
    postMessage({ type: "error", id: m.id, msg: nice(err) });
  }
};
