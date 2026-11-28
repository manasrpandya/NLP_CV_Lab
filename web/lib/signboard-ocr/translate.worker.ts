import { env, pipeline, type TranslationPipeline } from "@huggingface/transformers";
import { gpuDeadline, preferredBackend, type Backend, type Lang, type TranslateRequest } from "./types";

const revs = { en: "7aad72006a1588a9c3485ed6203aed99eebbc872", hi: "99853100ed9d932987a6816e8cf7b1b6742a6116" };
env.allowLocalModels = false;
const wasm = env.backends.onnx.wasm;
if (wasm) wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

let cached: { lang: Lang; backend: Backend; pipe: TranslationPipeline } | undefined;
const progress = (id: number, message: string) => postMessage({ id, kind: "progress", message });

async function translate(req: TranslateRequest, backend: Backend) {
  if (cached?.lang !== req.lang || cached.backend !== backend) {
    const old = cached;
    cached = undefined;
    if (old) void old.pipe.dispose().catch(() => undefined);
    const direction = req.lang === "en" ? "en-hi" : "hi-en";
    progress(req.id, "downloading the translator");
    const job = pipeline("translation", `Xenova/opus-mt-${direction}`, {
      revision: revs[req.lang],
      device: backend,
      dtype: "q8",
      progress_callback: (p) => {
        if (p.status === "progress" && p.file.endsWith(".onnx") && Number.isFinite(p.progress)) {
          progress(req.id, `downloading the translator · ${Math.floor(p.progress)}% of ${p.file.startsWith("encoder") ? "reader" : "writer"}`);
        }
      },
    });
    const pipe = backend === "webgpu" ? await gpuDeadline(job) : await job;
    cached = { lang: req.lang, backend, pipe };
  }
  const texts = [];
  for (const [i, line] of req.lines.entries()) {
    progress(req.id, `translating text group ${i + 1} of ${req.lines.length}`);
    const text = req.lang === "en" ? line.replace(/\b[A-Z]{4,}\b/g, (word) => word.toLowerCase()) : line;
    const job = cached.pipe(text, { num_beams: 1, max_new_tokens: 64 });
    const result = backend === "webgpu" ? await gpuDeadline(job) : await job;
    const row = result[0];
    texts.push(Array.isArray(row) ? row[0]?.translation_text ?? "" : row?.translation_text ?? "");
  }
  return texts;
}

self.onmessage = async ({ data: req }: MessageEvent<TranslateRequest>) => {
  const preferred = await preferredBackend(req.forceWasm || cached?.backend === "wasm");
  try {
    let result;
    try {
      result = await translate(req, preferred);
    } catch (error) {
      if (preferred === "wasm") throw error;
      progress(req.id, "switching translation to the cpu");
      result = await translate(req, "wasm");
    }
    postMessage({ id: req.id, kind: "result", result });
  } catch (error) {
    console.error(error);
    postMessage({ id: req.id, kind: "error", message: "the translator couldn’t start. you can copy the text that was read, or retry the download." });
  }
};
