"use client";

import { useEffect, useRef, useState } from "react";
import { Tip } from "@/components/ui/tip";
import type { Mode, Reply, Word } from "@/lib/image-captioning/protocol";

const samples = [
  { name: "dog", file: "dog.jpg" },
  { name: "cat", file: "cat.png" },
  { name: "coffee", file: "coffee.png" },
  { name: "astronaut", file: "astronaut.png" },
].map((s) => ({ ...s, src: `/image-captioning/${s.file}` }));

const modes = [
  { id: "safe", label: "safe", short: "more predictable wording", about: "picks the most likely word every time." },
  { id: "creative", label: "creative", short: "more varied wording", about: "draws each word from several likely choices." },
] as const;

function Heat({ weights }: { weights: number[] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    const side = Math.round(Math.sqrt(weights.length));
    const img = ctx.createImageData(side, side);
    const max = Math.max(...weights);
    weights.forEach((w, i) => {
      const v = max ? Math.sqrt(w / max) : 0;
      img.data.set([255, Math.round(210 * v), 24, Math.round(185 * v)], i * 4);
    });
    ctx.putImageData(img, 0, 0);
  }, [weights]);
  const side = Math.round(Math.sqrt(weights.length));
  return <canvas ref={canvas} width={side} height={side} aria-hidden className="pointer-events-none absolute inset-0 h-full w-full" />;
}

export function Demo() {
  const [image, setImage] = useState({ src: samples[0].src, name: samples[0].name });
  const [mode, setMode] = useState<Mode>("safe");
  const [words, setWords] = useState<Word[]>([]);
  const [alternatives, setAlternatives] = useState<Word[][]>([]);
  const [active, setActive] = useState(0);
  const [focus, setFocus] = useState<number | null>(null);
  const [status, setStatus] = useState("");
  const [loading, setLoading] = useState("");
  const [error, setError] = useState("");
  const worker = useRef<Worker | null>(null);
  const id = useRef(0);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (image.src.startsWith("blob:")) return () => URL.revokeObjectURL(image.src);
  }, [image.src]);

  useEffect(() => () => {
    worker.current?.terminate();
    worker.current = null;
  }, []);

  const run = (src: string, nextMode: Mode) => {
    setWords([]);
    setAlternatives([]);
    setFocus(null);
    setActive(0);
    setError("");
    setStatus("");
    setLoading("loading the caption model");
    id.current++;
    try {
      if (!worker.current) {
        worker.current = new Worker(new URL("../../lib/image-captioning/worker.ts", import.meta.url));
        worker.current.onerror = () => {
          setLoading("");
          setStatus("");
          setError("could not start the caption worker. try again.");
          worker.current?.terminate();
          worker.current = null;
        };
        worker.current.onmessage = ({ data }: MessageEvent<Reply>) => {
          if (data.id !== id.current) return;
          if (data.type === "loading") {
            setWords([]);
            setFocus(null);
            setLoading(data.pct === undefined ? "loading the caption model" :
              `downloading the model ${data.pct}% (${data.mb?.toFixed(1)} MB, first visit)`);
          } else if (data.type === "encoding") {
            setLoading("looking at the photo");
          } else if (data.type === "word") {
            setLoading("");
            setStatus("writing the caption and alternatives");
            setWords((prev) => [...prev, data.word]);
          } else if (data.type === "done") {
            setLoading("");
            setStatus("");
            setAlternatives(data.alternatives);
          } else {
            setLoading("");
            setStatus("");
            setError(data.message);
          }
        };
      }
      worker.current.postMessage({ id: id.current, image: src, mode: nextMode,
        wasm: new URLSearchParams(location.search).get("ep") === "wasm" });
    } catch {
      setLoading("");
      setError("could not open the caption worker.");
    }
  };

  const changeImage = (src: string, name: string) => {
    setImage({ src, name });
    run(src, mode);
  };

  const displayed = active === 0 ? words : alternatives[active - 1];
  const marked = focus === null ? undefined : displayed?.[focus];

  return (
    <div className="space-y-7">
      <section>
        <h2 className="mb-3 text-lg font-serif">1. pick a photo</h2>
        <div className="grid max-w-lg grid-cols-5 gap-2">
          {samples.map((sample) => (
            <button key={sample.name} type="button" aria-pressed={image.src === sample.src}
                    onClick={() => changeImage(sample.src, sample.name)}
                    className={`overflow-hidden rounded-md border bg-card text-sm hover:border-acc ${image.src === sample.src ? "border-acc" : "border-line"}`}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={sample.src} alt="" className="aspect-[4/3] w-full object-cover" />
              <span className="block py-1 text-xs sm:text-sm">{sample.name}</span>
            </button>
          ))}
          <button type="button" className="rounded-md border border-dashed border-line px-1 text-sm hover:border-acc"
                  onClick={() => input.current?.click()}>
            upload a photo
          </button>
          <input type="file" accept="image/*" ref={input} className="hidden" onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) changeImage(URL.createObjectURL(file), file.name);
            event.target.value = "";
          }} />
        </div>
      </section>

      <section>
        <h2 className="mb-3 text-lg font-serif">2. pick a writing style</h2>
        <div className="grid grid-cols-2 gap-2">
          {modes.map((m) => (
            <button key={m.id} type="button" aria-pressed={mode === m.id} onClick={() => {
              setMode(m.id);
              run(image.src, m.id);
            }} className={`rounded-md border p-3 text-left hover:border-acc ${mode === m.id ? "border-acc bg-acc/10" : "border-line bg-card"}`}>
              <span className="mr-2 font-medium">{m.label}</span>
              {m.id === "safe" && <span className="rounded-sm bg-acc px-1.5 py-0.5 text-xs text-bg">best</span>}
              <span className="mt-1 block text-sm text-mute">{m.short}</span>
            </button>
          ))}
        </div>
        <p className="mt-2 text-sm text-mute">{modes.find((m) => m.id === mode)?.about}</p>
      </section>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="flex min-h-48 items-center justify-center overflow-hidden rounded-md border border-line bg-card">
          <div className="relative max-w-full">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={image.src} alt={image.name} className="block max-h-[460px] max-w-full rounded-sm" />
            {marked && <Heat weights={marked.heat} />}
          </div>
        </div>
        <div className="relative flex min-h-52 flex-col justify-center rounded-md border border-line bg-card p-4 sm:p-6">
          <div className="mb-2 flex items-center gap-2 text-sm text-mute">
            <span>caption</span>
            <Tip label="what the highlighted patches show">
              brighter patches had higher attention for that word. bright patches can still be irrelevant.
            </Tip>
          </div>
          {!!displayed?.length && (
            <>
              <p className="flex flex-wrap gap-x-1 gap-y-1 font-serif text-2xl" aria-label={displayed.map((w) => w.text).join(" ")}>
                {displayed.map((w, i) => (
                  <button key={i} type="button" aria-pressed={focus === i}
                          onClick={() => setFocus(focus === i ? null : i)}
                          className={`rounded px-1 hover:text-acc ${focus === i ? "bg-acc/15 text-acc" : ""}`}>
                    {w.text}
                  </button>
                ))}
              </p>
              <p className="mt-3 text-sm text-mute">tap a word to highlight parts of the photo.</p>
            </>
          )}
          {!words.length && !loading && (
            <button type="button" className="w-fit rounded-md bg-acc px-3 py-2 text-sm font-medium text-bg"
                    onClick={() => run(image.src, mode)}>
              {error ? "try again" : "caption this photo"}
            </button>
          )}
          {error && <p role="alert" className="mt-3 break-words text-sm">{error}</p>}
          {status && <p role="status" className="mt-3 text-sm text-mute">{status}</p>}
          {loading && (
            <div role="status" className="absolute inset-0 flex items-center justify-center overflow-hidden rounded-md bg-card p-4 text-center text-sm">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={image.src} alt="" className="absolute h-full w-full object-cover opacity-20" />
              <span className="relative rounded-md bg-card/90 px-3 py-2">{loading}</span>
            </div>
          )}
        </div>
      </div>

      {!!alternatives.length && (
        <section>
          <h2 className="mb-2 text-lg font-serif">other captions</h2>
          <div className="flex flex-wrap gap-2">
            {[words, ...alternatives].map((alt, i) => (
              <button key={i} type="button" aria-pressed={active === i} onClick={() => {
                setActive(i);
                setFocus(null);
              }} className={`rounded-md border px-3 py-2 text-left text-sm hover:border-acc ${active === i ? "border-acc bg-acc/10" : "border-line"}`}>
                {i === 0 ? "first caption" : alt.map((w) => w.text).join(" ")}
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
