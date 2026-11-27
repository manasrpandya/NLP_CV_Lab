"use client";

import Image from "next/image";
import { useEffect, useRef, useState } from "react";

import { Tip } from "@/components/ui/tip";
import { labels, methods, type Method, type Prediction, type Reply, type Request } from "@/lib/multimodal-sentiment/types";

const samples = [
  { name: "morning coffee", file: "coffee", alt: "a cup of coffee on a wooden table",
    caption: "the first sip made my whole morning." },
  { name: "flooded street", file: "flood", alt: "a vehicle and soldiers on a flooded street",
    caption: "what a lovely day for a drive." },
  { name: "rocket launch", file: "rocket", alt: "a rocket on a launch pad at dusk",
    caption: "the launch is scheduled for this evening." },
];
const choices: Record<Method, { subtitle: string; summary: string }> = {
  "caption only": {
    subtitle: "read the words",
    summary: "the caption model reads the words on their own.",
  },
  "photo only": {
    subtitle: "look at the picture",
    summary: "the photo model looks at the picture on its own.",
  },
  combined: {
    subtitle: "use words and picture",
    summary: "the combined model decides how much to weigh the caption and the photo for this post.",
  },
};
const sampleUrl = (name: string) => `/multimodal-sentiment/${name}.webp`;
const tones = ["bg-[var(--sent-negative)]", "bg-[var(--sent-neutral)]", "bg-[var(--sent-positive)]"];
const palette = {
  "--sent-negative": "#bb6455", "--sent-neutral": "#798794", "--sent-positive": "#248479",
} as React.CSSProperties;
const pct = (x: number) => Math.round(100 * x);
const best = (xs: number[]) => xs.indexOf(Math.max(...xs));

function Scores({ method, selected, scores }: { method: Method; selected: boolean; scores?: number[] }) {
  return (
    <div className={`rounded-xl border p-3 sm:p-4 ${selected ? "border-acc bg-bg" : "border-line"}`}>
      <p className="text-sm text-mute">{method}</p>
      {scores ? (
        <>
          <p className="mt-1.5 font-serif text-xl text-ink sm:text-2xl">{labels[best(scores)]}</p>
          <dl className="mt-4 grid gap-2">
            {scores.map((s, i) => (
              <div key={labels[i]}>
                <div className="mb-1 flex flex-wrap justify-between gap-x-1 text-xs">
                  <dt>{labels[i]}</dt><dd className="font-mono text-mute">{pct(s)}%</dd>
                </div>
                <div className="h-1.5 overflow-hidden rounded bg-line">
                  <div className={`h-full rounded ${tones[i]}`} style={{ width: `${s * 100}%` }} />
                </div>
              </div>
            ))}
          </dl>
        </>
      ) : (
        <p className="mt-2 min-h-12 text-sm text-mute">awaiting prediction</p>
      )}
    </div>
  );
}

export function Demo() {
  const [sample, setSample] = useState(0);
  const [upload, setUpload] = useState<File>();
  const [preview, setPreview] = useState<string>();
  const [caption, setCaption] = useState(samples[0].caption);
  const [mode, setMode] = useState<Method>("combined");
  const [res, setRes] = useState<Prediction>();
  const [progress, setProgress] = useState<{ message: string; loaded?: number; total?: number }>();
  const [error, setError] = useState("");
  const [edited, setEdited] = useState(false);
  const worker = useRef<Worker>(null);
  const version = useRef(0);
  const active = useRef<number | undefined>(undefined);
  const seq = useRef(0);
  const url = upload ? preview : sampleUrl(samples[sample].file);
  const alt = upload ? "your uploaded photo" : samples[sample].alt;

  useEffect(() => () => worker.current?.terminate(), []);
  useEffect(() => {
    if (!upload) return;
    const objectUrl = URL.createObjectURL(upload);
    const frame = requestAnimationFrame(() => setPreview(objectUrl));
    return () => {
      cancelAnimationFrame(frame);
      URL.revokeObjectURL(objectUrl);
    };
  }, [upload]);

  function change() {
    version.current++;
    if (active.current !== undefined) setEdited(true);
    setRes(undefined);
    setError("");
  }

  function pick(i: number) {
    change();
    setUpload(undefined);
    setSample(i);
    setCaption(samples[i].caption);
  }

  function run() {
    if (active.current !== undefined || !caption.trim()) return;
    setError("");
    setEdited(false);
    setRes(undefined);
    setProgress({ message: "starting the models" });
    const id = ++seq.current;
    const v = version.current;
    active.current = id;
    try {
      worker.current ??= new Worker(new URL("../../lib/multimodal-sentiment/worker.ts", import.meta.url), {
        type: "module",
      });
      worker.current.onmessage = ({ data }: MessageEvent<Reply>) => {
        if (data.id !== active.current) return;
        if (data.type === "progress") {
          setProgress(data);
          return;
        }
        active.current = undefined;
        setProgress(undefined);
        if (v !== version.current) return;
        if (data.type === "out") setRes(data.prediction);
        else setError("the models could not read this pair. check your connection or try another photo.");
      };
      worker.current.onerror = () => {
        worker.current?.terminate();
        worker.current = null;
        active.current = undefined;
        setProgress(undefined);
        setError("the browser could not start the models. reload or try another browser.");
      };
      const request: Request = {
        id, caption, image: upload ?? sampleUrl(samples[sample].file),
        forceWasm: new URLSearchParams(window.location.search).get("ep") === "wasm",
      };
      worker.current.postMessage(request);
    } catch {
      active.current = undefined;
      setProgress(undefined);
      setError("the browser could not start the models. reload or try another browser.");
    }
  }

  return (
    <div style={palette}>
      <section aria-labelledby="pair-heading">
        <h2 id="pair-heading" className="mb-3 font-serif text-2xl">1. pick a photo and caption</h2>
        <div className="flex flex-wrap items-center gap-2">
          {samples.map((s, i) => (
            <button key={s.file} type="button" aria-pressed={!upload && sample === i} onClick={() => pick(i)}
              className={`rounded-lg border px-3 py-2 text-sm ${!upload && sample === i
                ? "border-acc text-acc" : "border-line bg-card hover:border-acc"}`}>
              {s.name}
            </button>
          ))}
          <label className="relative cursor-pointer rounded-lg border border-line bg-card px-3 py-2 text-sm hover:border-acc focus-within:ring-2 focus-within:ring-acc">
            upload a photo
            <input type="file" accept="image/*" className="sr-only" onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (!f) return;
              if (!f.type.startsWith("image/") || f.size > 15 * 1024 * 1024) {
                setError("choose an image file under 15 MB.");
                return;
              }
              change();
              setPreview(undefined);
              setUpload(f);
            }} />
          </label>
        </div>
        <div className="mt-3 grid gap-3 sm:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
          <div className="relative h-52 overflow-hidden rounded-xl border border-line bg-card sm:h-64">
            {url && <Image src={url} alt={alt} fill sizes="(max-width: 640px) 95vw, 55vw"
              className="object-contain" unoptimized />}
          </div>
          <div className="flex flex-col gap-2 rounded-xl border border-line bg-card p-4">
            <label htmlFor="sentiment-caption" className="text-sm font-medium">caption</label>
            <textarea id="sentiment-caption" value={caption} maxLength={600} rows={4}
              onChange={(e) => { change(); setCaption(e.target.value); }}
              placeholder="write a short caption"
              className="min-h-24 w-full flex-1 rounded-lg border border-line bg-bg p-3 focus:outline-2 focus:outline-acc" />
            <button type="button" onClick={run} disabled={!caption.trim() || !!progress}
              className="self-start rounded-lg bg-acc px-4 py-2 text-sm font-semibold text-bg disabled:opacity-55">
              {progress ? "analyzing…" : "analyze pair"}
            </button>
          </div>
        </div>
      </section>

      <section aria-labelledby="method-heading" className="mt-8">
        <h2 id="method-heading" className="mb-3 font-serif text-2xl">2. pick a method to inspect</h2>
        <div className="grid grid-cols-3 gap-2 sm:gap-3" role="group" aria-label="method to inspect">
          {methods.map((m) => (
            <button type="button" key={m} aria-pressed={mode === m} onClick={() => setMode(m)}
              className={`rounded-xl border px-2 py-3 text-left sm:p-4 ${m === mode
                ? "border-acc bg-card" : "border-line hover:border-acc"}`}>
              <span className="flex flex-wrap items-center gap-x-2 font-serif text-base sm:text-xl">
                {m}
                {m === "combined" && <span className="rounded bg-acc px-1.5 py-0.5 font-sans text-xs text-bg">best</span>}
              </span>
              <span className="mt-1 block text-xs text-mute sm:text-sm">{choices[m].subtitle}</span>
            </button>
          ))}
        </div>
        <p className="my-3 text-sm text-mute">{choices[mode].summary}</p>

        <div className="relative rounded-xl border border-line bg-card p-2 sm:p-4">
          <div className="mb-3 flex items-center gap-2 px-1 text-sm">
            <h3 className="font-medium">sentiment scores</h3>
            <Tip>each set of scores adds up to 100% before rounding. they describe the model&apos;s prediction.</Tip>
          </div>
          <div className="grid grid-cols-3 gap-1.5 sm:gap-3">
            {methods.map((m) => <Scores key={m} method={m} selected={m === mode} scores={res?.scores[m]} />)}
          </div>
          {res && (
            <div className="mt-4 rounded-lg border border-line px-3 py-3" aria-live="polite">
              <div className="mb-2 flex items-center gap-2 font-medium">
                weight in the combined result
                <Tip>the model blends two sets of class scores. these weights show the shares in that blend for this pair.</Tip>
              </div>
              <div className="flex h-2.5 overflow-hidden rounded-full bg-line" aria-hidden>
                <div className="bg-acc" style={{ width: `${pct(res.textWeight)}%` }} />
                <div className="flex-1 bg-mute" />
              </div>
              <div className="mt-1.5 flex justify-between gap-2 font-mono text-xs">
                <span>caption {pct(res.textWeight)}%</span><span>photo {100 - pct(res.textWeight)}%</span>
              </div>
              {best(res.scores["caption only"]) !== best(res.scores.combined) && (
                <p className="mt-2 text-sm text-mute">adding the photo changed the label from the caption alone.</p>
              )}
            </div>
          )}
          {progress && (
            <div role="status" className="absolute inset-0 flex items-center justify-center rounded-xl bg-card/95 p-3">
              <div className="flex max-w-full items-center gap-3 rounded-xl border border-line bg-bg p-3">
                {url && <Image src={url} alt="" width={52} height={52} className="size-13 rounded object-cover" unoptimized />}
                <div className="min-w-0">
                  <p className="max-w-60 truncate text-xs text-mute">
                    {edited ? "run again when this finishes to score your edits" : caption}
                  </p>
                  <p className="text-sm font-medium">
                    {progress.message}
                    {!!progress.total && ` ${pct((progress.loaded ?? 0) / progress.total)}%`}
                  </p>
                  {progress.total && progress.loaded !== undefined && (
                    <progress className="mt-1 h-1.5 w-full accent-acc" aria-label="model download"
                      value={progress.loaded} max={progress.total} />
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
        {error && <p role="alert" className="mt-2 text-sm text-mute">{error}</p>}
      </section>
    </div>
  );
}
