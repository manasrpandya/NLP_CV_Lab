"use client";

import { useEffect, useRef, useState, type ChangeEvent, type CSSProperties, type ReactNode } from "react";
import Image from "next/image";
import { Tip } from "@/components/ui/tip";
import type { Lang, Line, Prepared, Word, WorkerEvent } from "@/lib/signboard-ocr/types";

const samples: { id: string; name: string; lang: Lang }[] = [
  { id: "walkway", name: "walkway notice", lang: "en" },
  { id: "market", name: "market sign", lang: "en" },
  { id: "park", name: "park notice", lang: "hi" },
  { id: "seating", name: "reserved seating", lang: "hi" },
];
const directions = [
  { lang: "en", name: "english to hindi", hint: "read an english sign" },
  { lang: "hi", name: "hindi to english", hint: "read a hindi sign" },
] as const;
const sampleUrl = (id: string) => `/signboard-ocr/${id}.jpg`;
const button = "rounded-md border border-line bg-card px-3 py-2 text-sm hover:border-acc hover:text-acc disabled:cursor-wait disabled:opacity-50";

type Photo = { url: string; name: string; sample?: string; file?: File };
type Result = { key: string; ocr: Prepared; lines?: Line[] };
type Mode = "translated" | "boxes";

function Step({ n, children }: { n: number; children: ReactNode }) {
  return (
    <h2 className="mb-3 flex items-center gap-2 text-sm font-medium">
      <span className="grid size-6 place-items-center rounded-full bg-ink font-mono text-xs text-bg">{n}</span>
      {children}
    </h2>
  );
}

function Frame({ label, src, children }: { label: string; src: Photo; children?: ReactNode }) {
  return (
    <figure className="min-w-0 rounded-lg border border-line bg-card">
      <figcaption className="border-b border-line px-3 py-2 text-sm font-medium">{label}</figcaption>
      <div className="relative isolate overflow-hidden rounded-b-lg bg-black/10 [container-type:inline-size]">
        <Image unoptimized src={src.url} alt={src.name} width={960} height={600} className="block h-auto w-full" />
        {children}
      </div>
    </figure>
  );
}

function Boxes({ ocr, selected }: { ocr: Prepared; selected: number | null }) {
  return (
    <svg viewBox={`0 0 ${ocr.width} ${ocr.height}`} aria-hidden="true" className="pointer-events-none absolute inset-0 h-full w-full">
      {ocr.words.map(({ quad, text }, i) => (
        <g key={i}>
          <polygon
            points={quad.map((p) => p.join(",")).join(" ")}
            fill="#fb923c" fillOpacity={selected === i ? 0.5 : 0.15}
            stroke={text ? "#fdba74" : "#e5e7eb"} strokeWidth={selected === i ? 3 : 1.5}
            vectorEffect="non-scaling-stroke"
          />
        </g>
      ))}
    </svg>
  );
}

function Patch({ line, width, height, lang }: { line: Line; width: number; height: number; lang: string }) {
  const [a, b, , d] = line.quad;
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const w = Math.hypot(dx, dy), h = Math.hypot(d[0] - a[0], d[1] - a[1]);
  const chars = Array.from(line.translated).length;
  const wanted = Math.min(width * 0.74, Math.max(w, h * 0.18 * chars));
  const style: CSSProperties = {
    top: `${a[1] / height * 100}%`,
    left: `${Math.min(a[0], width - wanted) / width * 100}%`,
    width: `${wanted / width * 100}%`,
    minHeight: `${h / height * 100}%`,
    transform: `rotate(${Math.atan2(dy, dx)}rad)`,
    fontSize: `clamp(8px, ${Math.min(h * 0.73, wanted / Math.max(2, Math.min(28, chars) * 0.63)) / width * 100}cqw, 32px)`,
  };
  return (
    <span lang={lang} style={style} className="absolute grid origin-top-left place-items-center rounded-[2px] bg-neutral-950/95 px-[2px] text-center font-medium leading-tight break-words text-white">
      <span className="max-w-full">{line.translated}</span>
    </span>
  );
}

function Copy({ value, label }: { value: string; label: string }) {
  const [state, setState] = useState("");
  return (
    <button className={button} disabled={!value} onClick={async () => {
      try {
        await navigator.clipboard.writeText(value);
        setState("copied");
      } catch {
        setState("select the text to copy it");
      }
    }}>
      {state || label}
    </button>
  );
}

export function Demo() {
  const [photo, setPhoto] = useState<Photo>({ url: sampleUrl(samples[0].id), sample: samples[0].id, name: samples[0].name });
  const [lang, setLang] = useState<Lang>("en");
  const [mode, setMode] = useState<Mode>("translated");
  const [selected, setSelected] = useState<number | null>(null);
  const [result, setResult] = useState<Result>();
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const uploadUrl = useRef<string | undefined>(undefined);
  const ocrWorker = useRef<Worker | undefined>(undefined);
  const mtWorker = useRef<Worker | undefined>(undefined);
  const currentId = useRef(0);
  const key = `${photo.url}:${lang}`;
  const shown = result?.key === key ? result : undefined;
  const valid = shown?.ocr.words.filter((w) => w.text).length ?? 0;

  useEffect(() => () => {
    ocrWorker.current?.terminate();
    mtWorker.current?.terminate();
    if (uploadUrl.current) URL.revokeObjectURL(uploadUrl.current);
  }, []);

  function reset() {
    ++currentId.current;
    if (busy) {
      ocrWorker.current?.terminate();
      mtWorker.current?.terminate();
      ocrWorker.current = undefined;
      mtWorker.current = undefined;
    }
    setBusy(false);
    setResult(undefined);
    setStatus("");
    setSelected(null);
    setError("");
  }

  function choose(sample: (typeof samples)[number]) {
    if (photo.sample === sample.id && lang === sample.lang) return;
    if (uploadUrl.current) {
      URL.revokeObjectURL(uploadUrl.current);
      uploadUrl.current = undefined;
    }
    reset();
    setLang(sample.lang);
    setPhoto({ url: sampleUrl(sample.id), name: sample.name, sample: sample.id });
  }

  function upload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (!["image/jpeg", "image/png", "image/webp", "image/avif"].includes(file.type) || file.size > 20_000_000) {
      setError("choose a JPG, PNG, WebP or AVIF image under 20 MB.");
      return;
    }
    if (uploadUrl.current) URL.revokeObjectURL(uploadUrl.current);
    const url = URL.createObjectURL(file);
    uploadUrl.current = url;
    reset();
    setPhoto({ name: file.name, url, file });
  }

  async function run() {
    const id = ++currentId.current;
    const forceWasm = new URLSearchParams(window.location.search).get("ep") === "wasm";
    setError("");
    setStatus("opening the photo");
    setBusy(true);
    setResult(undefined);
    setSelected(null);
    const finish = (message = "") => {
      if (currentId.current !== id) return;
      setStatus("");
      setBusy(false);
      setError(message);
    };
    try {
      const blob = photo.file ?? await fetch(photo.url).then((r) => {
        if (!r.ok) throw new Error("sample unavailable");
        return r.blob();
      });
      if (currentId.current !== id) return;
      const reader = ocrWorker.current ??= new Worker(new URL("../../lib/signboard-ocr/ocr.worker.ts", import.meta.url), { type: "module" });
      reader.onerror = () => finish("the text reader couldn’t start in this browser.");
      reader.onmessage = ({ data }: MessageEvent<WorkerEvent<Prepared>>) => {
        if (data.id !== currentId.current) return;
        if (data.kind === "progress") return setStatus(data.message);
        if (data.kind === "error") return finish(data.message);
        const ocr = data.result;
        setResult({ key, ocr });
        if (!ocr.lines.length) return finish();
        let translator: Worker;
        try {
          translator = mtWorker.current ??= new Worker(new URL("../../lib/signboard-ocr/translate.worker.ts", import.meta.url), { type: "module" });
        } catch {
          return finish("the translator couldn’t start in this browser.");
        }
        translator.onerror = () => finish("the translator couldn’t start in this browser.");
        translator.onmessage = ({ data }: MessageEvent<WorkerEvent<string[]>>) => {
          if (data.id !== currentId.current) return;
          if (data.kind === "progress") return setStatus(data.message);
          if (data.kind === "error") return finish(data.message);
          const lines = ocr.lines.map((line, i) => ({ ...line, translated: data.result[i] || "" }));
          setResult({ key, ocr, lines });
          finish();
        };
        translator.postMessage({ id, lang, forceWasm, lines: ocr.lines.map((line) => line.text) });
      };
      reader.postMessage({ id, blob, lang, forceWasm });
    } catch {
      finish("the photo couldn’t be opened. choose another image and try again.");
    }
  }

  const target = lang === "en" ? "hi" : "en";
  const translated = shown?.lines?.map((line) => line.translated).join("\n") ?? "";
  const read = shown?.ocr.lines.map((line) => line.text).join("\n") ?? "";

  return (
    <div className="space-y-7">
      <section aria-label="choose a photo">
        <Step n={1}>choose a sign photo</Step>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {samples.map((sample) => (
            <button key={sample.id} aria-pressed={photo.sample === sample.id} onClick={() => choose(sample)}
              className={`overflow-hidden rounded-lg border bg-card text-left transition-colors hover:border-acc ${photo.sample === sample.id ? "border-acc ring-1 ring-acc" : "border-line"}`}>
              <Image src={sampleUrl(sample.id)} alt="" width={232} height={112} unoptimized className="aspect-[2.25] w-full object-cover" />
              <span className="flex flex-wrap items-baseline justify-between gap-x-2 px-2.5 py-2 text-sm">
                {sample.name}<span className="text-xs text-mute">{sample.lang === "en" ? "english" : "hindi"}</span>
              </span>
            </button>
          ))}
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <label className={`${button} cursor-pointer focus-within:ring-2 focus-within:ring-acc`}>
            upload a photo
            <input type="file" accept="image/jpeg,image/png,image/webp,image/avif" onChange={upload} className="sr-only" />
          </label>
          <span className="text-xs text-mute break-all">{photo.file ? photo.file.name : "JPG, PNG, WebP or AVIF"}</span>
        </div>
      </section>

      <section aria-label="translate a sign">
        <Step n={2}>pick a language direction</Step>
        <div className="grid grid-cols-2 gap-2">
          {directions.map((d) => (
            <button key={d.lang} aria-pressed={lang === d.lang} onClick={() => {
              if (lang === d.lang) return;
              reset();
              setLang(d.lang);
            }} className={`rounded-lg border p-3 text-left hover:border-acc ${lang === d.lang ? "border-acc bg-acc/10" : "border-line bg-card"}`}>
              <span className="block text-sm font-medium">{d.name}</span>
              <span className="block text-xs text-mute">{d.hint}</span>
            </button>
          ))}
        </div>
        <div className="my-3 flex flex-wrap items-center justify-between gap-3">
          <p className="text-sm text-mute">
            read the {lang === "en" ? "english" : "hindi"} text and place the {lang === "en" ? "hindi" : "english"} translation over the sign text.
          </p>
          <button className="rounded-md bg-acc px-4 py-2 text-sm font-medium text-bg hover:opacity-85 disabled:cursor-wait disabled:opacity-60" disabled={busy} onClick={run}>
            {busy ? "working…" : "translate sign"}
          </button>
        </div>
        <div className="grid items-start gap-3 sm:grid-cols-2">
          <Frame label="original photo" src={photo} />
          <Frame label="sign preview" src={photo}>
            {shown && (mode === "boxes" || !translated || busy) && <Boxes ocr={shown.ocr} selected={selected} />}
            {shown && mode === "translated" && !busy && shown.lines?.filter((line) => line.translated).map((line, i) => (
              <Patch key={i} line={line} width={shown.ocr.width} height={shown.ocr.height} lang={target} />
            ))}
            {busy && (
              <div className="absolute inset-0 grid place-items-center bg-black/55 px-4 text-center text-sm font-medium text-white" role="status">
                <span className="rounded-full bg-black/75 px-4 py-2">{status}</span>
              </div>
            )}
          </Frame>
        </div>
        {error && <p className="mt-3 rounded-md border border-line bg-card p-3 text-sm" role="alert">{error}</p>}
        {shown && !busy && <div className="mt-3 space-y-3">
          {valid === 0 ? <p className="text-sm text-mute" role="status">no readable text found. try a closer photo of the sign.</p> : <>
            <div className="flex flex-wrap items-center gap-2">
              <button className={button} aria-pressed={mode === "translated"} disabled={!translated} onClick={() => setMode("translated")}>show translation</button>
              <button className={button} aria-pressed={mode === "boxes"} onClick={() => setMode("boxes")}>show word boxes</button>
              <Tip label="about the word boxes">these are the regions the text reader found. a box without a word is a region it couldn’t read.</Tip>
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <section className="min-w-0 rounded-lg border border-line bg-card p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="font-serif text-xl">text read</h3>
                  <Copy key={read} value={read} label="copy text" />
                </div>
                <p className="mt-2 whitespace-pre-wrap break-words" lang={lang}>{read}</p>
                <ul className="mt-3 flex flex-wrap gap-1.5" aria-label="read words">
                  {shown.ocr.words.map((word: Word, i: number) => word.text && (
                    <li key={i}>
                      <button className="max-w-full break-all rounded border border-line px-2 py-1 text-xs hover:border-acc aria-pressed:border-acc aria-pressed:bg-acc/10"
                        lang={lang} aria-pressed={selected === i} onClick={() => {
                          setMode("boxes");
                          setSelected(selected === i ? null : i);
                        }}>
                        {word.text}
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
              <section className="min-w-0 rounded-lg border border-line bg-card p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="font-serif text-xl">translation</h3>
                  <Copy key={translated} value={translated} label="copy translation" />
                </div>
                <p className="mt-2 whitespace-pre-wrap break-words" lang={target} aria-live="polite">{translated || "translation unavailable"}</p>
              </section>
            </div>
          </>}
        </div>}
      </section>
    </div>
  );
}
