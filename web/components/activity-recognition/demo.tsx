"use client";

/* eslint-disable @next/next/no-img-element */
import { useEffect, useRef, useState } from "react";

import { Tip } from "@/components/ui/tip";
import { sampleFrames, type Frame } from "@/lib/activity-recognition/frames";
import { clipLimit, frameCount, labels, methods, percent, uploadLimit, winner,
  type Method, type Prediction, type Reply, type Request } from "@/lib/activity-recognition/types";
import samples from "@/public/activity-recognition/credits.json";

type Clip = { url: string; label: string; index: number; upload?: File };
type Preview = Frame & { url: string };
type FrameState = { clip: Clip; frames?: Preview[]; count: number; error?: string };

function sample(i: number): Clip {
  const src = samples[i];
  return { url: `/activity-recognition/${src.file}`, label: src.label, index: i };
}

function ClipVideo({ clip, controls }: { clip: Clip; controls?: boolean }) {
  return (
    <video
      key={clip.url}
      src={clip.url}
      controls={controls}
      muted
      playsInline
      preload="auto"
      aria-label={clip.label}
      className="block aspect-video w-full bg-black object-contain"
    />
  );
}

function Insight({
  frames, prediction, active, onSelect,
}: { frames: Preview[]; prediction: Prediction; active: number; onSelect: (i: number) => void }) {
  const strongest = winner(prediction.impact);
  const best = prediction.impact[strongest] >= 0.0005 ? strongest : -1;
  const maxImpact = Math.max(0.01, ...prediction.impact.map(Math.abs));
  const shown = prediction.timeline[active];
  const shownTop = winner(shown);
  const selectedImpact = prediction.impact[active] * 100;

  return (
    <div className="mt-4 grid gap-3 md:grid-cols-2">
      <div className="min-w-0 rounded-md border border-line bg-card p-4">
        <h3 className="flex items-center gap-2 font-serif text-xl">
          prediction over time
          <Tip label="about prediction over time">
            each point uses the frames up to that moment. the bar shows the top action’s confidence at that time.
          </Tip>
        </h3>
        <div className="mt-3 flex items-center justify-between gap-2 text-sm">
          <span>{labels[shownTop]} <span className="ml-1 font-mono text-acc">{percent(shown[shownTop])}</span></span>
          <span className="font-mono text-xs text-mute">{frames[active].time.toFixed(1)} s</span>
        </div>
        <ol className="mt-2 grid grid-cols-8 gap-1">
          {prediction.timeline.map((scores, i) => {
            const idx = winner(scores);
            const time = frames[i].time.toFixed(1);
            return (
              <li key={i} className="min-w-0">
                <button type="button" aria-pressed={i === active} aria-label={`${time} seconds: ${labels[idx]}, ${percent(scores[idx])}`}
                  onClick={() => onSelect(i)} title={`${labels[idx]} · ${percent(scores[idx])}`}
                  className={`flex w-full flex-col items-center gap-1 rounded-sm border p-1 hover:border-acc ${i === active ? "border-acc" : "border-transparent"}`}>
                  <span className="relative block h-12 w-full overflow-hidden rounded-sm bg-line/55">
                    <span className={`absolute inset-x-0 bottom-0 ${i === active ? "bg-acc" : "bg-mute/70"}`}
                      style={{ height: percent(scores[idx]) }} />
                  </span>
                  <span className="font-mono text-[10px] leading-none text-mute sm:text-xs">{time}s</span>
                </button>
              </li>
            );
          })}
        </ol>
        <p className="mt-3 text-sm text-mute">select a moment to see its frame and prediction.</p>
      </div>

      <div className="min-w-0 rounded-md border border-line bg-card p-4">
        <h3 className="flex items-center gap-2 font-serif text-xl">
          which frames helped?
          <Tip label="about frame contribution">
            each value is the full clip winner’s score minus its score with that frame left out.
            a positive value helped support the winner. a negative value held its score down.
          </Tip>
        </h3>
        <div className="mt-3 flex items-center justify-between gap-2 text-sm">
          <span>{best < 0 ? "no large drop from one frame" : `biggest drop without frame ${best + 1}`}</span>
          {best >= 0 && <span className="font-mono text-xs text-acc">−{(prediction.impact[best] * 100).toFixed(1)} pp</span>}
        </div>
        <ol className="mt-2 grid grid-cols-8 gap-1">
          {prediction.impact.map((v, i) => {
            const pts = (Math.abs(v) * 100).toFixed(1);
            const signed = pts === "0.0" ? pts : `${v < 0 ? "−" : "+"}${pts}`;
            return (
              <li key={i} className="min-w-0">
                <button type="button" aria-pressed={i === active} onClick={() => onSelect(i)}
                  aria-label={`frame ${i + 1}: ${signed} percentage points`}
                  className={`flex w-full flex-col items-center gap-1 rounded-sm border p-1 hover:border-acc ${i === active ? "border-acc" : "border-transparent"}`}>
                  <span className="relative block h-12 w-full overflow-hidden rounded-sm bg-line/40">
                    <span className="absolute inset-x-0 top-1/2 border-t border-mute/50" />
                    <span className={`absolute inset-x-0 ${v < 0 ? "top-1/2 bg-mute/70" : "bottom-1/2 bg-acc"}`}
                      style={{ height: percent(Math.abs(v) / (2 * maxImpact)) }} />
                  </span>
                  <span className="font-mono text-[10px] leading-none text-mute sm:text-xs">{i + 1}</span>
                </button>
              </li>
            );
          })}
        </ol>
        <p className="mt-3 text-sm text-mute">
          {Math.abs(selectedImpact) < 0.05
            ? `leaving out frame ${active + 1} barely changed the score.`
            : `leaving out frame ${active + 1} ${selectedImpact > 0 ? "lowered" : "raised"} the score by ${Math.abs(selectedImpact).toFixed(1)} percentage points.`}
        </p>
      </div>
    </div>
  );
}

export function Demo({ recommended }: { recommended: Method }) {
  const [selection, setSelection] = useState(() => ({ id: 0, clip: sample(0), method: recommended }));
  const [frameState, setFrameState] = useState<FrameState | null>(null);
  const [reply, setReply] = useState<Reply | null>(null);
  const [active, setActive] = useState(frameCount - 1);
  const [fileError, setFileError] = useState("");
  const worker = useRef<Worker | null>(null);
  const runningId = useRef(0);
  const nextClip = useRef(samples.length);
  const { id, clip, method } = selection;
  const f = frameState?.clip === clip ? frameState : null;
  const status = reply?.id === id ? reply : null;
  const frames = f?.frames;
  const out = status?.kind === "result" && frames ? status.prediction : null;
  const error = f?.error ?? (status?.kind === "error" ? status.text : "");
  const progress = status?.kind === "progress" ? status : null;
  const clipTitle = clip.upload ? "your uploaded clip" : clip.label;
  const top = out ? winner(out.scores) : 0;

  useEffect(() => () => {
    worker.current?.terminate();
    worker.current = null;
  }, []);

  useEffect(() => {
    const abort = new AbortController();
    let urls: string[] = [];
    void sampleFrames(clip.url, abort.signal, (count) => {
      if (!abort.signal.aborted) setFrameState({ clip, count });
    }).then((result) => {
      if (abort.signal.aborted) return;
      const previews = result.map((frame) => ({ ...frame, url: URL.createObjectURL(frame.image) }));
      urls = previews.map((frame) => frame.url);
      setFrameState({ clip, count: result.length, frames: previews });
    }).catch((err: unknown) => {
      if (abort.signal.aborted) return;
      setFrameState({ clip, count: 0, error: err instanceof Error ? err.message : "the clip couldn’t be opened." });
    });
    return () => {
      abort.abort();
      urls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [clip]);

  useEffect(() => () => {
    if (clip.upload) URL.revokeObjectURL(clip.url);
  }, [clip]);

  useEffect(() => {
    runningId.current = id;
    const invalidate: Request = { kind: "invalidate", id, clip: clip.index };
    worker.current?.postMessage(invalidate);
    if (!frames) return;

    function onError() {
      const text = "the browser couldn’t start the video model. try again.";
      setReply({ id: runningId.current, kind: "error", text });
    }

    try {
      if (!worker.current) {
        const w = new Worker(new URL("../../lib/activity-recognition/worker.ts", import.meta.url), { type: "module" });
        w.onmessage = ({ data }: MessageEvent<Reply>) => {
          if (runningId.current === data.id) setReply(data);
        };
        w.onerror = () => {
          onError();
          w.terminate();
          if (worker.current === w) worker.current = null;
        };
        worker.current = w;
      }
      const job: Request = {
        kind: "run", id, clip: clip.index, images: frames.map((frame) => frame.image), method,
        forceWasm: new URLSearchParams(location.search).get("ep") === "wasm",
      };
      worker.current.postMessage(job);
    } catch {
      const timer = setTimeout(onError, 0);
      return () => clearTimeout(timer);
    }
  }, [clip.index, frames, id, method]);

  function choose(next: Clip, nextMethod: Method) {
    setSelection((sel) => ({ id: sel.id + 1, clip: next, method: nextMethod }));
    setActive(frameCount - 1);
    setFileError("");
  }

  return (
    <section aria-label="video activity demo">
      <h2 className="mb-3 flex items-center gap-2 font-serif text-2xl">
        1. pick a clip
        <Tip label="supported clip lengths and formats">
          use any clip your browser can play, up to {clipLimit} seconds and {uploadLimit} MB. MP4 is a good starting point.
        </Tip>
      </h2>
      <div className="flex flex-wrap gap-2">
        {samples.map((s, i) => (
          <button type="button" key={s.file} onClick={() => clip.index !== i && choose(sample(i), method)}
            aria-pressed={clip.index === i}
            className={`min-h-11 rounded-md border px-3 py-2 text-sm hover:border-acc ${clip.index === i ? "border-acc bg-acc/8" : "border-line bg-card"}`}>
            {s.label}
          </button>
        ))}
        <label className={`inline-flex min-h-11 cursor-pointer items-center rounded-md border border-dashed px-3 py-2 text-sm hover:border-acc focus-within:outline-2 focus-within:outline-acc ${clip.upload ? "border-acc bg-acc/8" : "border-line"}`}>
          upload a clip
          <input type="file" accept="video/*,.mp4,.mov,.webm,.ogg" className="sr-only" onChange={(e) => {
            const file = e.currentTarget.files?.[0];
            e.currentTarget.value = "";
            if (!file) return;
            if (file.size > uploadLimit * 1024 ** 2) {
              setFileError(`choose a video file up to ${uploadLimit} MB.`);
              return;
            }
            choose({ url: URL.createObjectURL(file), label: file.name, upload: file, index: nextClip.current++ }, method);
          }} />
        </label>
      </div>
      {fileError && <p className="mt-2 text-sm text-acc" role="alert">{fileError}</p>}
      {clip.upload && <p className="mt-2 break-all text-sm text-mute">{clip.label}</p>}

      <h2 className="mt-7 mb-3 font-serif text-2xl">2. pick a method</h2>
      <div role="group" aria-label="activity method" className="grid grid-cols-3 gap-2">
        {methods.map((m) => (
          <button key={m.id} type="button" aria-pressed={m.id === method} onClick={() => m.id !== method && choose(clip, m.id)}
            className={`flex min-w-0 flex-col items-start rounded-md border px-2.5 py-3 text-left hover:border-acc sm:px-4 ${m.id === method ? "border-acc bg-acc/8" : "border-line bg-card"}`}>
            <span className="flex flex-wrap items-baseline gap-1.5 font-serif text-lg leading-none sm:text-xl">
              {m.title}
              {m.id === recommended && <span className="rounded-sm bg-acc px-1.5 py-0.5 font-mono text-[10px] text-bg">best</span>}
            </span>
            <span className="mt-1.5 block text-xs text-mute sm:text-sm">{m.sub}</span>
          </button>
        ))}
      </div>
      <p className="mt-2 mb-4 text-sm text-mute">{methods.find((m) => m.id === method)?.description}</p>

      <div className="grid gap-3 sm:grid-cols-2">
        <figure className="order-2 min-w-0 overflow-hidden rounded-md border border-line bg-card sm:order-1">
          <figcaption className="truncate px-3 py-2 text-sm text-mute">{clipTitle}</figcaption>
          <ClipVideo clip={clip} controls />
        </figure>

        <figure data-backend={out?.backend} className="order-1 min-w-0 overflow-hidden rounded-md border border-line bg-card sm:order-2">
          <figcaption className="flex flex-wrap items-center justify-between gap-x-2 px-3 py-2 text-sm">
            <span className="text-mute">predicted action</span>
            {out && <span className="flex items-center gap-1.5">
              <span aria-live="polite">{labels[top]} <span className="font-mono text-acc">{percent(out.scores[top])}</span></span>
              <Tip label="about confidence">
                this score compares the eight known actions. a high score can still be wrong, especially for other actions.
              </Tip>
            </span>}
          </figcaption>
          <div className="relative">
            {out && frames ?
              <img src={frames[active].url} alt={`frame at ${frames[active].time.toFixed(1)} seconds`}
                className="block aspect-video w-full bg-black object-contain" /> :
              <ClipVideo clip={clip} />}
            {!out && (
              <div className="absolute inset-0 grid place-items-center bg-black/55 p-3">
                {error ?
                  <div role="alert" className="w-full max-w-60 rounded-md border border-line bg-card px-4 py-3 text-sm shadow">
                    <p>{error}</p>
                    {!f?.error && <button type="button" className="mt-2 text-acc underline" onClick={() => choose(clip, method)}>retry</button>}
                  </div> :
                  <div role="status" className="w-full max-w-64 rounded-md border border-line bg-card px-4 py-3 text-sm shadow">
                    <p>{progress?.text ?? (frames ? "starting the model" : f?.count ? `sampling frames (${f.count}/${frameCount})` : "opening the clip")}</p>
                    {progress?.pct !== undefined && <>
                      <progress max={100} value={progress.pct} aria-label="model download" className="mt-2 block h-2 w-full accent-acc" />
                      <p className="mt-1 font-mono text-xs text-mute">{progress.pct}%</p>
                    </>}
                  </div>}
              </div>
            )}
          </div>
        </figure>
      </div>

      {frames && (
        <div className="mt-4">
          <h3 className="mb-2 flex items-center gap-2 text-sm">
            sampled frames
            <Tip label="about sampled frames">
              the clip is split into eight equal parts, and the model reads one image from the middle of each part.
              select a frame to inspect it.
            </Tip>
          </h3>
          <ol className="grid grid-cols-4 gap-2 sm:grid-cols-8">
            {frames.map((frame, i) => (
              <li key={frame.time}>
                <button type="button" aria-pressed={active === i} aria-label={`frame ${i + 1} at ${frame.time.toFixed(1)} seconds`}
                  onClick={() => setActive(i)}
                  className={`block w-full overflow-hidden rounded-md border bg-card hover:border-acc ${active === i ? "border-acc ring-1 ring-acc" : "border-line"}`}>
                  <img src={frame.url} alt="" className="aspect-video w-full object-cover" />
                  <span className="block px-1 py-1 text-center font-mono text-xs text-mute">{frame.time.toFixed(1)}s</span>
                </button>
              </li>
            ))}
          </ol>
        </div>
      )}
      {out && frames && <Insight frames={frames} prediction={out} active={active} onSelect={setActive} />}
    </section>
  );
}
