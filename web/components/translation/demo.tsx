"use client";

import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { Tip } from "@/components/ui/tip";
import type { Alignment } from "@/lib/translation/alignment";
import samples from "@/lib/translation/samples.json";

type Mode = "live" | "compare";
type Update = {
  id: number;
  kind: string;
  text?: string;
  chunk?: string;
  pct?: number;
  file?: string;
  alignment?: Alignment | null;
  backend?: string;
  message?: string;
};

const maxChars = 400;
const initialSample = samples.find((s) => s.label === "shopping") ?? samples[0];
const modes = [
  { value: "live", label: "our model", sub: "translate your own text" },
  { value: "compare", label: "compare models", sub: "try a sample sentence" },
] as const;

export function Demo() {
  const [text, setText] = useState(initialSample.source);
  const [mode, setMode] = useState<Mode>("live");
  const [out, setOut] = useState("");
  const [align, setAlign] = useState<Alignment | null>(null);
  const [active, setActive] = useState<number | null>(null);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [backend, setBackend] = useState("");
  const worker = useRef<Worker | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const request = useRef(0);
  const listeners = useRef<AbortController | null>(null);
  const selected = samples.find((s) => s.source === text.trim());

  useEffect(() => () => {
    listeners.current?.abort();
    worker.current?.terminate();
    clearTimeout(timer.current);
  }, []);

  function reset() {
    listeners.current?.abort();
    if (progress) {
      worker.current?.terminate();
      worker.current = null;
    }
    clearTimeout(timer.current);
    request.current++;
    setOut("");
    setAlign(null);
    setActive(null);
    setProgress("");
    setError("");
  }

  function input(value: string) {
    reset();
    setText(value.slice(0, maxChars));
  }

  function choose(value: Mode) {
    if (value === mode) return;
    reset();
    setMode(value);
    if (value === "compare" && !selected) setText(initialSample.source);
  }

  async function upload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    if (file.size > 16384) {
      setError("choose a text file under 16 kB");
      return;
    }
    try {
      const value = await file.text();
      if (!value.trim() || value.includes("\0")) {
        setError("choose a plain text file with an english sentence");
        return;
      }
      input(value.trim());
      setMode("live");
    } catch {
      setError("the file could not be read");
    }
  }

  function run(forceWasm = new URLSearchParams(location.search).get("ep") === "wasm") {
    const src = text.trim();
    if (!src) return;
    reset();
    const id = request.current;
    const w = worker.current ?? new Worker(new URL("../../lib/translation/worker.ts", import.meta.url), {
      type: "module",
    });
    worker.current = w;
    const ctrl = new AbortController();
    listeners.current = ctrl;
    const opts = { signal: ctrl.signal };
    let ep = forceWasm ? "wasm" : "";
    const arm = (ms: number) => {
      clearTimeout(timer.current);
      timer.current = setTimeout(() => {
        w.terminate();
        worker.current = null;
        if (ep === "webgpu") {
          run(true);
        } else {
          setProgress("");
          setError("the model stopped responding. try again.");
        }
      }, ms);
    };
    setProgress("opening the model…");
    arm(120_000);
    w.addEventListener("error", () => {
      clearTimeout(timer.current);
      w.terminate();
      worker.current = null;
      setProgress("");
      setError("the model worker could not start. try again.");
    }, opts);
    w.addEventListener("message", ({ data }: MessageEvent<Update>) => {
      if (data.id !== request.current) return;
      switch (data.kind) {
        case "backend":
          ep = data.backend ?? ep;
          break;
        case "download":
          setProgress(`downloading the ${data.file?.includes("encoder") ? "reader" : "writer"} ${data.pct}%`);
          arm(120_000);
          break;
        case "running":
          setProgress("translating…");
          arm(ep === "webgpu" ? 30_000 : 120_000);
          break;
        case "chunk":
          setOut((prev) => prev + data.chunk);
          setProgress("writing hindi…");
          arm(ep === "webgpu" ? 30_000 : 120_000);
          break;
        case "fallback":
          ep = "wasm";
          setOut("");
          setProgress("switching to browser CPU…");
          arm(120_000);
          break;
        case "result":
          clearTimeout(timer.current);
          setOut(data.text ?? "");
          setAlign(data.alignment ?? null);
          setProgress("");
          setBackend(data.backend ?? "");
          break;
        case "error":
          clearTimeout(timer.current);
          setProgress("");
          setError(data.message || "translation failed. try again.");
      }
    }, opts);
    w.postMessage({ id, text: src, forceWasm });
  }

  const shown = out || (mode === "compare" && !progress && !error ? selected?.tuned : "");
  const weight = active === null ? [] : align?.weights[active] ?? [];
  const top = Math.max(0, ...weight);
  return (
    <section aria-label="english to hindi translator" className="space-y-6">
      <div>
        <h2 className="font-serif text-2xl">1. enter english</h2>
        <div className="mt-3 flex flex-wrap gap-2">
          {samples.map((s) => (
            <button key={s.label} type="button" aria-pressed={s === selected} onClick={() => input(s.source)}
              className={`rounded border px-3 py-1.5 text-sm ${s === selected ? "border-acc bg-acc/10 text-acc" : "border-line hover:border-acc"}`}>
              {s.label}
            </button>
          ))}
          <label className="cursor-pointer rounded border border-line px-3 py-1.5 text-sm hover:border-acc focus-within:border-acc">
            upload .txt
            <input type="file" accept=".txt,text/plain" onChange={upload} className="sr-only" />
          </label>
        </div>
        <label htmlFor="translation-input" className="sr-only">english sentence</label>
        <textarea id="translation-input" value={text} maxLength={maxChars} rows={3}
          onChange={(e) => { input(e.target.value); setMode("live"); }}
          className="mt-3 w-full resize-y rounded border border-line bg-card p-3 outline-none focus:border-acc" />
      </div>
      <div>
        <h2 className="font-serif text-2xl">2. choose a method</h2>
        <div className="mt-3 grid grid-cols-2 gap-2">
          {modes.map((m) => (
            <button key={m.value} type="button" aria-pressed={mode === m.value} onClick={() => choose(m.value)}
              className={`rounded border p-3 text-left ${mode === m.value ? "border-acc bg-acc/10" : "border-line hover:border-acc"}`}>
              <span className="font-medium">{m.label}</span>
              {m.value === "live" && <span className="ml-2 rounded bg-acc px-1.5 py-0.5 text-xs text-bg">best</span>}
              <span className="mt-1 block text-sm text-mute">{m.sub}</span>
            </button>
          ))}
        </div>
        <p className="mt-3 text-sm text-mute">
          {mode === "live" ? "our model learned from existing translations, then practised on IIT Bombay sentence pairs."
            : "see what the same sentence looks like from our model and from a smaller model trained from scratch."}
        </p>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <div className={`rounded border border-line bg-card p-4 ${mode === "compare" ? "sm:col-span-2" : ""}`}>
          <h3 className="mb-3 text-sm text-mute">english</h3>
          <p className="break-words">
            {align?.source.length ? align.source.map((word, i) => {
              const strength = top > 0 ? (weight[i] ?? 0) / top : 0;
              const style = strength >= 0.55
                ? { backgroundColor: `color-mix(in srgb, var(--acc) ${Math.round(10 + strength * 25)}%, transparent)` }
                : undefined;
              return <span key={i} style={style} className="rounded">{word}{" "}</span>;
            }) : text}
          </p>
        </div>
        <div className="relative min-h-32 rounded border border-line bg-card p-4">
          <h3 className="mb-3 flex items-center gap-2 text-sm text-mute">
            hindi{mode === "compare" ? " · our model" : ""}
            <Tip>point to a hindi word to see which english words had the strongest attention. attention shows where the model looked as it generated each piece.</Tip>
          </h3>
          <div aria-live={progress ? "off" : "polite"} className="break-words">
            {align?.target.length ? (
              <p lang="hi" className="text-lg leading-loose">
                {align.target.map((word, i) => (
                  <button key={i} type="button" onMouseEnter={() => setActive(i)} onMouseLeave={() => setActive(null)}
                    onFocus={() => setActive(i)} onBlur={() => setActive(null)} onClick={() => setActive(i)}
                    className={`mr-1 max-w-full break-all rounded px-0.5 hover:bg-acc/20 focus-visible:outline-acc ${active === i ? "bg-acc/25" : ""}`}>
                    {word}
                  </button>
                ))}
              </p>
            ) : shown ? <p lang="hi" className="text-lg">{shown}</p> : <p className="text-mute">{progress ? text : "your translation will appear here."}</p>}
          </div>
          {progress && <div role="status" className="pointer-events-none absolute inset-x-0 bottom-0 rounded-b border-t border-line bg-card/95 px-4 py-2 text-sm text-mute">{progress}</div>}
        </div>
        {mode === "compare" && selected && (
          <div className="rounded border border-line bg-card p-4">
            <h3 className="mb-2 text-sm text-mute">hindi · transformer from scratch <Tip>this output was saved from the lab’s small transformer. pick another bundled sentence to compare its translation.</Tip></h3>
            <p lang="hi" className="text-lg">{selected.scratch || "the model returned an empty translation."}</p>
          </div>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" disabled={!text.trim() || !!progress} onClick={() => run()}
          className="rounded bg-acc px-5 py-2.5 font-medium text-bg disabled:opacity-40">
          translate
        </button>
        {backend && out && <span className="text-sm text-mute">{backend === "wasm" ? "browser CPU" : "WebGPU"} <Tip>this is where the translation ran on your device.</Tip></span>}
      </div>
      {error && <p role="alert" className="break-words text-sm text-mute">{error}</p>}
    </section>
  );
}
