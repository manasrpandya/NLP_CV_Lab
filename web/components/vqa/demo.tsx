"use client";

import { useEffect, useRef, useState } from "react";
import { Tip } from "@/components/ui/tip";
import { side, type Ask, type Mode, type Reply } from "@/lib/vqa/protocol";

const samples = [
  { key: "chelsea", name: "cat", alt: "a tabby cat looking past the camera",
    questions: ["is this a cat?", "what animal is pictured?", "how many cats are there?"] },
  { key: "coffee", name: "coffee", alt: "a cup of coffee on a wooden table",
    questions: ["what is in the cup?", "what is the table made of?", "is there a spoon?"] },
  { key: "astronaut", name: "astronaut", alt: "an astronaut in an orange suit",
    questions: ["is there a flag?", "what color is the suit?", "what is the person wearing?"] },
];

const modes = [
  { id: "fast", name: "fast (ours)", description: "choose a short answer" },
  { id: "detailed", name: "detailed (VLM)", description: "write a fresh answer" },
] as const;

type Answer = Extract<Reply, { kind: "answer" }>;

export function Demo() {
  const [sample, setSample] = useState(0);
  const [upload, setUpload] = useState<{ url: string; name: string }>();
  const [question, setQuestion] = useState(samples[0].questions[0]);
  const [mode, setMode] = useState<Mode>("fast");
  const [answer, setAnswer] = useState<Answer>();
  const [heat, setHeat] = useState<number[]>();
  const [showHeat, setShowHeat] = useState(true);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const worker = useRef<Worker | null>(null);
  const seq = useRef(0);
  const file = useRef<HTMLInputElement>(null);
  const src = upload?.url ?? `/vqa/${samples[sample].key}.jpg`;
  const alt = upload?.name ?? samples[sample].alt;
  const suggested = upload
    ? ["what is in this picture?", "what colors can you see?", "is there a person?"]
    : samples[sample].questions;

  useEffect(() => () => { worker.current?.terminate(); worker.current = null; }, []);
  useEffect(() => () => { if (upload) URL.revokeObjectURL(upload.url); }, [upload]);

  function invalidate() {
    worker.current?.postMessage({ id: ++seq.current, cancel: true });
    setAnswer(undefined);
    setHeat(undefined);
    setBusy("");
    setError("");
  }

  function ask(explain = false) {
    const q = question.trim();
    if (!q) return;
    setError("");
    setBusy(explain ? "checking which image regions matter" : "opening the model");
    if (!explain) {
      setAnswer(undefined);
      setHeat(undefined);
    }
    if (!worker.current) {
      worker.current = new Worker(new URL("../../lib/vqa/worker.ts", import.meta.url), { type: "module" });
      worker.current.onmessage = ({ data }: MessageEvent<Reply>) => {
        if (data.id !== seq.current) return;
        if (data.kind === "progress") setBusy(data.text);
        if (data.kind === "answer") setAnswer(data);
        if (data.kind === "heat") setHeat(data.cells);
        if (data.kind === "done" || data.kind === "error") setBusy("");
        if (data.kind === "error") setError(data.message);
      };
      worker.current.onerror = () => {
        setBusy("");
        setError("the browser could not start the model. reload the page to try again.");
        worker.current?.terminate();
        worker.current = null;
      };
    }
    const req: Ask = { id: ++seq.current, mode, question: q, explain,
      image: new URL(src, window.location.href).href,
      wasm: new URLSearchParams(window.location.search).get("ep") === "wasm" };
    worker.current.postMessage(req);
  }

  function pick(i: number) {
    invalidate();
    setSample(i);
    setUpload(undefined);
    setQuestion(samples[i].questions[0]);
  }

  return (
    <form onSubmit={(e) => { e.preventDefault(); if (!busy) ask(); }} className="space-y-6">
      <section aria-labelledby="vqa-input">
        <h2 id="vqa-input" className="mb-3 font-serif text-2xl">1. pick a picture and question</h2>
        <div className="flex flex-wrap items-stretch gap-2">
          {samples.map((s, i) => (
            <button type="button" key={s.key} onClick={() => pick(i)} aria-pressed={!upload && i === sample}
              className={`flex items-center gap-2 rounded-md border px-2 py-1.5 text-sm transition hover:border-acc ${!upload && i === sample ? "border-acc bg-acc/10" : "border-line bg-card"}`}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img alt="" src={`/vqa/${s.key}.jpg`} className="size-9 rounded-sm object-cover" />
              <span className="pr-1">{s.name}</span>
            </button>
          ))}
          <button type="button" onClick={() => file.current?.click()}
            className="rounded-md border border-dashed border-line px-3 text-sm hover:border-acc">
            upload a picture
          </button>
          <input ref={file} hidden type="file" accept="image/*" aria-label="upload a picture" onChange={(e) => {
            const selected = e.target.files?.[0];
            e.target.value = "";
            if (!selected) return;
            invalidate();
            if (!selected.type.startsWith("image/") || selected.size > 15 * 1024 * 1024) {
              setError("choose an image under 15 MB.");
              return;
            }
            setUpload({ url: URL.createObjectURL(selected), name: selected.name });
            setQuestion("");
          }} />
        </div>
        <label htmlFor="vqa-question" className="mt-4 block text-sm text-mute">your question</label>
        <input id="vqa-question" type="text" maxLength={180} value={question}
          className="mt-1 w-full rounded-md border border-line bg-card px-3 py-2 text-sm outline-none focus:border-acc"
          placeholder="e.g. what color is the cup?" onChange={(e) => { invalidate(); setQuestion(e.target.value); }} />
        <div className="mt-2 flex flex-wrap gap-1.5">
          {suggested.map((q) => (
            <button key={q} type="button" aria-pressed={q === question}
              onClick={() => { invalidate(); setQuestion(q); }}
              className={`rounded-full border px-2.5 py-1 text-xs hover:border-acc ${q === question ? "border-acc text-acc" : "border-line text-mute"}`}>
              {q}
            </button>
          ))}
        </div>
      </section>

      <section aria-labelledby="vqa-method">
        <h2 id="vqa-method" className="mb-3 font-serif text-2xl">2. pick how to answer</h2>
        <div className="grid grid-cols-2 gap-2">
          {modes.map((m) => (
            <button type="button" key={m.id} aria-pressed={mode === m.id}
              onClick={() => { if (mode !== m.id) { invalidate(); setMode(m.id); } }}
              className={`rounded-md border px-3 py-2.5 text-left hover:border-acc sm:px-4 ${mode === m.id ? "border-acc bg-acc/10" : "border-line bg-card"}`}>
              <span className="flex flex-wrap items-center gap-2 font-serif text-lg">
                {m.name}
                {m.id === "fast" && <span className="rounded-sm bg-acc px-1.5 py-0.5 font-mono text-[10px] leading-none text-bg">best</span>}
              </span>
              <span className="block text-xs text-mute">{m.description}</span>
            </button>
          ))}
        </div>
        <p className="my-2 text-sm text-mute">
          {mode === "fast" ? "the fast model ranks answers it learned in training." : "the detailed model writes its own answer, with a larger first download."}
        </p>
        <div className="mb-3 flex items-center justify-between gap-2">
          <button type="submit" disabled={!question.trim() || !!busy}
            className="rounded-md bg-acc px-4 py-2 text-sm font-medium text-bg disabled:opacity-50">ask question</button>
          {heat && <label className="flex items-center gap-2 text-sm text-mute">
            <input type="checkbox" checked={showHeat} onChange={(e) => setShowHeat(e.target.checked)} />
            show image map
          </label>}
          {mode === "detailed" && answer && !heat && !busy && (
            <button type="button" onClick={() => ask(true)} className="text-sm text-acc underline">show image map</button>
          )}
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <figure className="overflow-hidden rounded-lg border border-line bg-card">
            <div className={`relative mx-auto ${mode === "fast" ? "aspect-square max-w-[400px]" : "w-fit"}`}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={src} alt={alt} className={mode === "fast" ? "size-full object-cover" : "max-h-[400px] w-auto"} />
              {heat && showHeat && (
                <div aria-hidden="true" className="pointer-events-none absolute inset-0 grid mix-blend-screen"
                  style={{ gridTemplateColumns: `repeat(${side}, 1fr)` }}>
                  {heat.map((value, i) => <div key={i} style={{ background: `rgba(251, 83, 13, ${value * 0.72})` }} />)}
                </div>
              )}
            </div>
            <figcaption className="border-t border-line px-3 py-2 text-xs text-mute">
              {mode === "fast" ? "centre crop used by the fast model" : "full picture used by the detailed model"}
              {heat && showHeat && <span className="ml-2">
                <Tip label="how to read the image map">
                  {mode === "fast"
                    ? "brighter squares show where covering the image lowered the chosen answer’s score. brightness is relative within this picture."
                    : "orange squares show where covering the image changed the written answer. small wording changes count."}
                </Tip>
              </span>}
            </figcaption>
          </figure>

          <div aria-busy={!!busy && !answer} className="relative min-h-56 overflow-hidden rounded-lg border border-line bg-card">
            {!answer && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={src} alt="" className="absolute inset-0 size-full object-cover opacity-20" />
            )}
            <div className="relative p-4 sm:p-5" aria-live="polite">
              {!answer && <p className="text-sm text-mute">{busy ? busy : "your answer will appear here."}</p>}
              {answer && <>
                <p className="mb-1 text-xs text-mute">answer</p>
                <p className="break-words font-serif text-3xl leading-snug">{answer.answer}</p>
                {answer.choices.length > 0 && <>
                  <div className="mt-3 flex items-center gap-2 text-sm">
                    <span className="font-mono text-acc">{Math.round(answer.choices[0].score * 100)}%</span> confidence
                    <Tip label="what confidence means">this percentage is the model’s share of the score across its learned answers. unseen answers have no score.</Tip>
                  </div>
                  <p className="mb-1 mt-4 text-xs text-mute">other answers</p>
                  {answer.choices.slice(1).map((c) => (
                    <div key={c.answer} className="flex items-center justify-between gap-2 border-t border-line py-1.5 text-sm">
                      <span>{c.answer}</span>
                      <span className="font-mono text-xs text-mute">{(c.score * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </>}
                <div className="mt-3 flex items-center gap-2 text-xs text-mute">
                  <span className="font-mono">{answer.backend === "wasm" ? "CPU" : "WebGPU"} · {(answer.ms / 1000).toFixed(2)} s</span>
                  <Tip label="what the running time includes">time to process the image and question and return an answer. model downloads and the image map are timed separately.</Tip>
                </div>
                {heat && showHeat && !heat.some(Boolean) && (
                  <p className="mt-2 text-xs text-mute">{mode === "fast" ? "covering a single square did not lower the answer score." : "covering a single square kept the written answer the same."}</p>
                )}
                {busy && <p className="mt-3 text-xs text-acc" role="status">{busy}</p>}
              </>}
              {error && <p className="mt-2 text-sm text-ink" role="alert">{error}</p>}
            </div>
          </div>
        </div>
      </section>
    </form>
  );
}
