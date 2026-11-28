"use client";

/* eslint-disable @next/next/no-img-element */
import { useCallback, useEffect, useRef, useState } from "react";

import { Tip } from "@/components/ui/tip";
import { eyeInfo, gaze, type Mode } from "@/lib/facial-landmarks/geometry";
import model from "@/lib/facial-landmarks/model.json";
import type { Event, Job } from "@/lib/facial-landmarks/worker";

import { Detail, Overlay } from "./overlay";

const assets = "/facial-landmarks";
const samples = [
  { src: `${assets}/astronaut.jpg`, title: "astronaut", alt: "eileen collins in an orange flight suit" },
  { src: `${assets}/crew.jpg`, title: "apollo crew", alt: "three apollo 11 astronauts in a group portrait" },
];
const modes = [
  { id: "landmarks", title: "landmarks", sub: "face points and eye state" },
  { id: "haar", title: "classic", sub: "eye boxes from contrast" },
] as const;
const describe = {
  landmarks: "trace the eyes, nose, mouth and face outline, then estimate whether each eye is open.",
  haar: "scan the upper part of each face for contrast patterns that resemble an eye.",
};
type Source = { src: string | Blob; url: string; alt: string };
const fromSample = (i: number): Source => ({ ...samples[i], url: samples[i].src });
type Request = { id: number; source: Source; mode: Mode };
type Status = { id: number; kind: "starting" } | Event;

export function Demo() {
  const [req, setReq] = useState<Request>({ id: 0, source: fromSample(0), mode: "landmarks" });
  const [status, setStatus] = useState<Status>({ id: 0, kind: "starting" });
  const [active, setActive] = useState(0);
  const [im, setIm] = useState<HTMLImageElement | null>(null);
  const [fileError, setFileError] = useState("");
  const worker = useRef<Worker | null>(null);
  const loadedImage = useCallback((node: HTMLImageElement | null) => {
    if (node?.complete && node.naturalWidth) setIm(node);
  }, []);
  const { source, mode } = req;
  const current = status.id === req.id ? status : null;
  const done = current?.kind === "done" ? current : null;
  const err = current?.kind === "error" ? current.text : "";
  const progress = !done && !err ? current?.kind === "progress" ? current.text : "opening the photo" : "";
  const openingPhoto = !im && !!progress;
  const face = done?.faces[active];
  const pair = face?.points ? eyeInfo(face.points, model.earThreshold) : null;

  useEffect(() => {
    const w = new Worker(new URL("../../lib/facial-landmarks/worker.ts", import.meta.url), { type: "module" });
    worker.current = w;
    w.onmessage = ({ data }: MessageEvent<Event>) => setStatus((s) => data.id >= s.id ? data : s);
    w.onerror = () => setStatus((s) => ({ id: s.id, kind: "error", text: "the browser could not start the photo worker." }));
    return () => w.terminate();
  }, []);

  useEffect(() => {
    const job: Job = {
      id: req.id, src: source.src, mode,
      forceWasm: new URLSearchParams(location.search).get("ep") === "wasm",
    };
    worker.current?.postMessage(job);
  }, [req.id, source, mode]);

  useEffect(() => () => {
    if (source.src instanceof Blob) URL.revokeObjectURL(source.url);
  }, [source]);

  function start(nextSource: Source, nextMode: Mode) {
    const id = req.id + 1;
    setReq({ id, source: nextSource, mode: nextMode });
    setStatus({ id, kind: "starting" });
    setActive(0);
    setFileError("");
    if (nextSource !== source) setIm(null);
  }

  return (
    <section aria-label="photo demo">
      <h2 className="mb-3 font-serif text-2xl">1. pick a photo</h2>
      <div className="flex flex-wrap items-stretch gap-2">
        {samples.map((s, i) => (
          <button key={s.src} type="button" disabled={openingPhoto} aria-pressed={source.url === s.src}
            className={`inline-flex min-h-12 items-center gap-2 rounded-md border pr-3 text-sm hover:border-acc ${source.url === s.src ? "border-acc bg-acc/8" : "border-line bg-card"}`}
            onClick={() => { if (source.url !== s.src) start(fromSample(i), mode); }}>
            <img src={s.src} alt="" className="size-12 rounded-l-md object-cover" />
            {s.title}
          </button>
        ))}
        <label className="inline-flex min-h-12 cursor-pointer items-center rounded-md border border-dashed border-line px-4 text-sm hover:border-acc focus-within:outline-2 focus-within:outline-acc">
          upload a photo
          <input className="sr-only" type="file" accept="image/*" disabled={openingPhoto} onChange={(e) => {
            const file = e.currentTarget.files?.[0];
            e.currentTarget.value = "";
            if (!file) return;
            if (!file.type.startsWith("image/") || file.size > 25 * 1024 ** 2) {
              setFileError("choose an image file up to 25 MB.");
              return;
            }
            start({ src: file, url: URL.createObjectURL(file), alt: "your uploaded photo" }, mode);
          }} />
        </label>
      </div>
      {fileError && <p role="alert" className="mt-2 text-sm text-acc">{fileError}</p>}

      <h2 className="mt-7 mb-3 font-serif text-2xl">2. pick a method</h2>
      <div className="grid grid-cols-2 gap-2" aria-label="method">
        {modes.map((m) => (
          <button key={m.id} type="button" disabled={openingPhoto} aria-pressed={mode === m.id}
            className={`rounded-md border px-3 py-3 text-left hover:border-acc sm:px-4 ${mode === m.id ? "border-acc bg-acc/8" : "border-line bg-card"}`}
            onClick={() => { if (mode !== m.id) start(source, m.id); }}>
            <span className="flex flex-wrap items-center gap-x-2 font-serif text-xl leading-none">
              {m.title}
              {m.id === "landmarks" && <span className="rounded-sm bg-acc px-1.5 py-0.5 font-mono text-[10px] leading-none text-bg">best</span>}
            </span>
            <span className="mt-1.5 block text-xs text-mute">{m.sub}</span>
          </button>
        ))}
      </div>
      <p className="mt-2 mb-4 text-sm text-mute">{describe[mode]}</p>

      <div className="grid items-start gap-3 sm:grid-cols-2">
        <figure className="order-2 overflow-hidden rounded-md border border-line bg-card sm:order-1">
          <figcaption className="border-b border-line px-3 py-2 text-xs text-mute">photo</figcaption>
          <img src={source.url} alt={source.alt} className="block w-full" />
        </figure>
        <figure data-backend={done?.backend} className="order-1 overflow-hidden rounded-md border border-line bg-card sm:order-2">
          <figcaption className="flex flex-wrap justify-between gap-2 border-b border-line px-3 py-2 text-xs text-mute">
            <span>result</span>
            {done && <span aria-live="polite">
              {done.faces.length ? `${done.faces.length} ${done.faces.length === 1 ? "face" : "faces"} found` : "no faces found"}
            </span>}
          </figcaption>
          <div className={err && !im ? "relative min-h-32" : "relative"}>
            <img ref={loadedImage} key={source.url} src={source.url} alt="photo with detection overlays"
              onLoad={(e) => setIm(e.currentTarget)} className="block w-full" />
            {done && <Overlay {...done} active={active} threshold={model.earThreshold} onSelect={setActive} />}
            {progress && <div role="status" className="absolute inset-0 grid place-items-center bg-ink/35 p-3">
              <span className="flex items-center gap-2 rounded-md border border-line bg-card px-3 py-2 text-sm text-ink shadow">
                <span className="size-2 animate-pulse rounded-full bg-acc motion-reduce:animate-none" />
                {progress}
              </span>
            </div>}
            {err && <div role="alert" className="absolute inset-0 grid place-items-center bg-ink/40 p-3">
              <div className="max-w-xs rounded-md border border-line bg-card p-3 text-sm">
                <p>{err}</p>
                <button type="button" onClick={() => start(source, mode)} className="mt-2 text-acc underline">retry</button>
              </div>
            </div>}
          </div>
        </figure>
      </div>

      {face && im && (
        <div className="mt-4 rounded-md border border-line bg-card p-3">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="mr-2 font-serif text-xl">face zoom</h3>
            {done.faces.map((_, n) => <button type="button" key={n} aria-pressed={n === active}
              className={`rounded border px-2.5 py-1 text-sm hover:border-acc ${n === active ? "border-acc text-acc" : "border-line"}`}
              onClick={() => setActive(n)}>face {n + 1}</button>)}
          </div>
          <div className="mt-3 grid items-center gap-4 sm:grid-cols-[minmax(0,15rem)_1fr]">
            <div className="max-w-64 overflow-hidden rounded border border-line">
              <Detail im={im} face={face} active={active} threshold={model.earThreshold} />
            </div>
            <div className="space-y-2 text-sm">
              {pair ? <>
                <p>image left eye <span className="ml-1 font-medium">{pair[0].open ? "open" : "closed"}</span></p>
                <p>image right eye <span className="ml-1 font-medium">{pair[1].open ? "open" : "closed"}</span></p>
                <p className="flex flex-wrap items-center gap-2">
                  pupil direction <span className="font-medium">{gaze(pair)}</span>
                  <Tip label="about pupil direction">where the pupils sit between the eye corners gives a rough horizontal cue. glasses, pose and tiny faces can throw it off.</Tip>
                </p>
              </> : <p>{face.eyes?.length || "no"} eye {face.eyes?.length === 1 ? "box" : "boxes"} found by the classic detector.</p>}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
