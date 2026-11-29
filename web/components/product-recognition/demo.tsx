"use client";

import Image from "next/image";
import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { Tip } from "@/components/ui/tip";
import { assets, type Catalog, type Mode, type Reply, type Request, type Result } from "@/lib/product-recognition/types";

const choices = [
  { id: "zero", title: "match words", sub: "compare the photo with labels",
    summary: "CLIP compares the photo with short phrases for each possible label." },
  { id: "probe", title: "learned labels", sub: "use examples from the catalogue",
    summary: "CLIP reads the photo and a small classifier trained on catalogue photos picks the labels." },
  { id: "mobile", title: "compact model", sub: "use a smaller photo classifier",
    summary: "MobileNet predicts the labels directly. Similar products still use the same CLIP search." },
] as const;

type Input = { key: number; source: string; label: string; blob?: File };
const imageClass = "aspect-square h-auto w-full bg-white object-contain";
const control = "cursor-pointer border border-line px-3 py-2 text-sm transition-colors hover:border-acc focus-visible:outline-2 focus-visible:outline-acc";

export function Demo({ data }: { data: Catalog }) {
  const first = data.samples[0];
  const [input, setInput] = useState<Input>({ key: first.id, source: `${assets}/${first.file}`, label: first.type });
  const [mode, setMode] = useState<Mode>("probe");
  const [tone, setTone] = useState<"plain" | "marketing">("plain");
  const [result, setResult] = useState<Result>();
  const [started, setStarted] = useState(false);
  const [progress, setProgress] = useState<Extract<Reply, { kind: "progress" }>>();
  const [issue, setIssue] = useState<string>();
  const [inputIssue, setInputIssue] = useState<string>();
  const id = useRef(0);
  const uploadId = useRef(0);
  const worker = useRef<Worker | null>(null);
  const uploadRef = useRef<HTMLInputElement>(null);

  useEffect(() => () => worker.current?.terminate(), []);
  useEffect(() => () => { if (input.blob) URL.revokeObjectURL(input.source); }, [input]);

  function run(next: Input, method: Mode) {
    const request = ++id.current;
    setStarted(true);
    setIssue(undefined);
    setResult(undefined);
    setProgress({ id: request, kind: "progress", message: "getting the models ready" });

    if (!worker.current) {
      worker.current = new Worker(new URL("../../lib/product-recognition/worker.ts", import.meta.url), { type: "module" });
      worker.current.onmessage = ({ data }: MessageEvent<Reply>) => {
        if (data.id !== id.current) return;
        if (data.kind === "progress") setProgress(data);
        else {
          setProgress(undefined);
          if (data.kind === "result") setResult(data.result);
          else setIssue(data.message);
        }
      };
      worker.current.onerror = () => {
        setProgress(undefined);
        setIssue("the browser could not start the model. try again.");
        worker.current?.terminate();
        worker.current = null;
      };
    }

    worker.current.postMessage({
      id: request, image: next.blob ?? next.source, imageKey: next.key, mode: method,
      forceWasm: new URLSearchParams(location.search).get("ep") === "wasm",
    } satisfies Request);
  }

  function pick(next: Input) {
    setInputIssue(undefined);
    setInput(next);
    run(next, mode);
  }

  function upload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (!/^(image\/(jpeg|png|webp))$/.test(file.type)) {
      setInputIssue("choose a jpeg, png or webp photo.");
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      setInputIssue("choose a photo smaller than 15 MB.");
      return;
    }
    pick({ key: --uploadId.current, source: URL.createObjectURL(file), label: "your photo", blob: file });
  }

  const method = choices.find((c) => c.id === mode)!;
  const attrs = result?.fields.map((f) => f.value.toLowerCase());
  const audience = attrs?.[3];
  const range = audience === "unisex" ? "unisex" : audience + "’s";
  const description = attrs && (tone === "plain"
    ? `${attrs[2]} ${attrs[1]} · ${attrs[3]} · ${attrs[4]} wear.`
    : `refresh your ${attrs[4]} look with ${attrs[2]} ${attrs[1]} from the ${range} range.`);

  return (
    <div className="space-y-8">
      <section aria-labelledby="product-pick">
        <h2 id="product-pick" className="mb-3 font-serif text-2xl">1. pick a photo</h2>
        <div className="grid grid-cols-4 gap-2 sm:grid-cols-8">
          {data.samples.map((item) => (
            <button className={`group cursor-pointer overflow-hidden border text-left transition-colors hover:border-acc ${input.key === item.id ? "border-acc" : "border-line"}`}
              key={item.id} type="button" aria-pressed={input.key === item.id}
              onClick={() => pick({ key: item.id, source: `${assets}/${item.file}`, label: item.type })}>
              <Image className={imageClass} src={`${assets}/${item.file}`} alt="" width={96} height={96} unoptimized />
              <span className="block min-h-8 p-1.5 text-xs leading-tight lowercase">{item.type}</span>
            </button>
          ))}
        </div>
        <input ref={uploadRef} type="file" accept="image/jpeg,image/png,image/webp" onChange={upload} className="hidden" />
        <button type="button" className={`mt-3 ${control}`} onClick={() => uploadRef.current?.click()}>upload a photo</button>
        {inputIssue && <p className="mt-2 text-sm text-acc" role="alert">{inputIssue}</p>}
      </section>

      <section aria-labelledby="product-method">
        <h2 id="product-method" className="mb-3 font-serif text-2xl">2. pick a method</h2>
        <div className="grid grid-cols-3 gap-2 sm:gap-3">
          {choices.map((c) => (
            <button key={c.id} type="button" aria-pressed={c.id === mode}
              onClick={() => { setMode(c.id); run(input, c.id); }}
              className={`min-h-22 cursor-pointer border p-2 text-left transition-colors hover:border-acc sm:p-4 ${mode === c.id ? "border-acc bg-acc/8" : "border-line bg-card"}`}>
              <span className="font-serif text-base leading-tight sm:text-xl">{c.title}</span>
              {c.id === "probe" && <span className="ml-1 inline-block bg-acc px-1.5 text-[10px] text-bg">best</span>}
              <span className="mt-1 block text-xs text-mute">{c.sub}</span>
            </button>
          ))}
        </div>
        <p className="my-3 text-sm text-mute">{method.summary}</p>

        <div className="grid gap-3 md:grid-cols-[minmax(0,1fr)_minmax(0,2fr)]">
          <figure className="border border-line bg-card p-3">
            <figcaption className="mb-2 text-xs text-mute">selected photo</figcaption>
            <Image className={imageClass} src={input.source} alt={input.label.toLowerCase()} width={240} height={240} unoptimized />
          </figure>
          <div aria-busy={!!progress} className="relative min-h-52 border border-line bg-card p-4 sm:p-6">
            {result && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center gap-2">
                  {result.fields.map((f) => (
                    <span key={f.name} className="border border-line px-2.5 py-1.5 text-sm lowercase">
                      <span className="block text-[10px] text-mute">{f.name === "gender" ? "audience" : f.name === "usage" ? "use" : f.name}</span>
                      {f.value} <span className="ml-1 font-mono text-xs text-acc">{Math.round(f.confidence * 100)}%</span>
                    </span>
                  ))}
                  <Tip label="what do the confidence scores mean?">confidence is the model’s estimate among the available labels. a high score can still be wrong on an unfamiliar photo.</Tip>
                </div>
                <div className="border-t border-line pt-4">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <p className="text-xs text-mute">generated title & description</p>
                    <div aria-label="description tone" role="group" className="flex gap-1">
                      {(["plain", "marketing"] as const).map((t) => (
                        <button type="button" key={t} aria-pressed={tone === t} onClick={() => setTone(t)}
                          className={`${control} ${tone === t ? "border-acc bg-acc/8" : ""}`}>{t}</button>
                      ))}
                    </div>
                  </div>
                  <h3 data-testid="product-title" className="font-serif text-2xl leading-tight">{result.title}</h3>
                  <p className="mt-2 text-sm text-mute">{description}</p>
                </div>
                <div className="border-t border-line pt-4">
                  <h3 className="mb-2 font-serif text-xl">similar products <Tip label="how are similar products picked?">the search compares the photo with saved catalogue photos and shows the four closest matches.</Tip></h3>
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                    {result.matches.map((i) => {
                      const item = data.catalogue[i];
                      return (
                        <figure key={item.id} className="border border-line">
                          <Image className={imageClass} src={`${assets}/${item.file}`} alt={item.title} width={96} height={96} unoptimized />
                          <figcaption className="p-1.5 text-xs lowercase">{item.type}</figcaption>
                        </figure>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}
            {!result && !issue && (
              <div className="grid h-full min-h-44 place-items-center">
                <Image className="h-auto w-40 bg-white object-contain" src={input.source} alt="" width={160} height={160} unoptimized />
                {!started && <button type="button" className={`mt-3 bg-acc text-bg ${control}`} onClick={() => run(input, mode)}>recognise this photo</button>}
              </div>
            )}
            {progress && (
              <div role="status" className="absolute inset-0 grid place-items-center bg-bg/80 p-3 text-center">
                <div>
                  <p className="text-sm">{progress.message}{progress.percent !== undefined && <> <span className="font-mono">{progress.percent}%</span></>}</p>
                  {progress.percent !== undefined && <progress className="mt-2 h-1.5 w-36 accent-acc" max={100} value={progress.percent} />}
                </div>
              </div>
            )}
            {issue && (
              <div role="alert" className="grid h-full place-content-center text-center">
                <p className="mb-2 text-sm">{issue}</p>
                <button type="button" className={control} onClick={() => run(input, mode)}>try again</button>
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
