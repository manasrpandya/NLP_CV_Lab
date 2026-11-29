"use client";

import { useCallback, useEffect, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { Tip } from "@/components/ui/tip";
import { classes, Counter, Tracker, type Crossing, type Line, type Observation, type Point } from "@/lib/vehicle-counting/track.mjs";
import { inputSize, type Mode } from "@/lib/vehicle-counting/models";
import type { Frame, Reply } from "@/lib/vehicle-counting/worker";

const clips: { id: string; name: string; line: Line }[] = [
  { id: "39501", name: "daytime highway", line: [[0.05, 0.49], [0.95, 0.49]] },
  { id: "40701", name: "busy junction", line: [[0.5, 0.22], [0.5, 0.98]] },
  { id: "40763", name: "night traffic", line: [[0.52, 0.26], [0.52, 0.95]] },
  { id: "39361", name: "sunny side road", line: [[0.05, 0.61], [0.95, 0.61]] },
];
const modes: { key: Mode; name: string; sub: string }[] = [
  { key: "tuned", name: "traffic-trained", sub: "learned from traffic cameras" },
  { key: "coco", name: "general-purpose", sub: "trained on everyday photos" },
];
const colors = ["#5eead4", "#fbbf24", "#fda4af", "#c4b5fd"];
const asset = (id: string, ext: string) => `/vehicle-counting/${id}.${ext}`;
const clipSrc = (clip: (typeof clips)[number]) => asset(clip.id, "mp4");
const uploadLine: Line = [[0.1, 0.6], [0.9, 0.6]];
type Phase = "idle" | "preparing" | "playing" | "paused" | "complete" | "error";
type Draw = { a: Point; b: Point; down: Point | null };
type Source = { url: string; label: string; poster?: string; bundled?: string; line: Line };

function sourceFor(clip: (typeof clips)[number]): Source {
  return { url: clipSrc(clip), poster: asset(clip.id, "jpg"), label: clip.name, bundled: clip.id, line: clip.line };
}

function Step({ n, children }: { n: number; children: ReactNode }) {
  return (
    <h2 className="mb-2 flex items-center gap-2 text-sm font-medium">
      <span className="grid size-5 place-items-center rounded-full bg-ink font-mono text-[11px] text-bg">{n}</span>
      {children}
    </h2>
  );
}

function clock(t: number) {
  const sec = Math.floor(t);
  return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
}

function paint(canvas: HTMLCanvasElement, [a, b]: Line, tracks: Observation[], draft: boolean) {
  const { width: w, height: h } = canvas;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, w, h);
  const font = Math.max(12, Math.min(16, w * 0.026));
  ctx.font = `600 ${font}px monospace`;
  for (const tr of tracks) {
    const [x1, y1, x2, y2] = tr.box;
    const color = colors[tr.cls];
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
    const tag = `${classes[tr.cls]} #${tr.id}`;
    const tagWidth = ctx.measureText(tag).width + 8;
    const tx = Math.min(x1 * w, w - tagWidth);
    const ty = Math.max(0, y1 * h - font - 5);
    ctx.fillStyle = color;
    ctx.fillRect(tx, ty, tagWidth, font + 5);
    ctx.fillStyle = "#12181a";
    ctx.fillText(tag, tx + 4, ty + font);
  }
  const dx = (b[0] - a[0]) * w, dy = (b[1] - a[1]) * h;
  const ax = a[0] * w, ay = a[1] * h;
  const bx = b[0] * w, by = b[1] * h;
  const len = Math.hypot(dx, dy);
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(bx, by);
  ctx.strokeStyle = "#12181a";
  ctx.lineWidth = 6;
  ctx.stroke();
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 2.5;
  ctx.setLineDash(draft ? [6, 4] : []);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#fff";
  for (const [x, y] of [[ax, ay], [bx, by]]) {
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, 2 * Math.PI);
    ctx.fill();
  }
  if (len < 12) return;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const [name, sign] of [["a", -1], ["b", 1]] as const) {
    const x = Math.max(10, Math.min(w - 10, (ax + bx) / 2 - sign * dy / len * 16));
    const y = Math.max(10, Math.min(h - 10, (ay + by) / 2 + sign * dx / len * 16));
    ctx.fillStyle = "#12181a";
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.fillText(name, x, y);
  }
  ctx.textAlign = "start";
  ctx.textBaseline = "alphabetic";
}

export function Demo() {
  const [src, setSrc] = useState(() => sourceFor(clips[0]));
  const [mode, setMode] = useState<Mode>("tuned");
  const [line, setLine] = useState<Line>(clips[0].line);
  const [phase, setPhase] = useState<Phase>("idle");
  const [message, setMessage] = useState("");
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [ratio, setRatio] = useState(16 / 9);
  const [events, setEvents] = useState<Crossing[]>([]);
  const [tracks, setTracks] = useState<Observation[]>([]);
  const [backend, setBackend] = useState("");
  const [editing, setEditing] = useState(false);
  const [draw, setDraw] = useState<Draw | null>(null);
  const [surfaceSize, setSurfaceSize] = useState({ width: 640, height: 360 });

  const video = useRef<HTMLVideoElement>(null);
  const surface = useRef<HTMLCanvasElement>(null);
  const capture = useRef<CanvasRenderingContext2D | null>(null);
  const worker = useRef<Worker | null>(null);
  const tracker = useRef(new Tracker());
  const counter = useRef<Counter | null>(null);
  const run = useRef(0);
  const busy = useRef(false);
  const warming = useRef(false);
  const last = useRef(-Infinity);
  const upload = useRef<string | null>(null);

  const syncMetadata = useCallback((v: HTMLVideoElement) => {
    setRatio(v.videoWidth / v.videoHeight || 16 / 9);
    setDuration(Number.isFinite(v.duration) ? v.duration : 0);
  }, []);

  const attachVideo = useCallback((v: HTMLVideoElement | null) => {
    video.current = v;
    if (v && v.readyState > 0) syncMetadata(v);
  }, [syncMetadata]);

  useEffect(() => {
    const canvas = document.createElement("canvas");
    capture.current = canvas.getContext("2d", { alpha: false, willReadFrequently: true });
    const wk = new Worker(new URL("../../lib/vehicle-counting/worker.ts", import.meta.url), { type: "module" });
    worker.current = wk;
    wk.onmessage = ({ data }: MessageEvent<Reply>) => {
      if (data.id !== run.current) return;
      if (data.kind === "progress") {
        setMessage(data.text);
        return;
      }
      busy.current = false;
      if (data.kind !== "frame") {
        video.current?.pause();
        setMessage(data.text);
        setPhase("error");
        return;
      }
      const vid = video.current;
      if (!vid) return;
      const seen = tracker.current.update(data.detections, data.time);
      const crossings = counter.current?.update(seen, data.time) ?? [];
      setTracks(seen);
      if (crossings.length) setEvents(prev => [...prev, ...crossings]);
      setBackend(data.backend === "webgpu" ? "gpu" : "cpu");
      // keep a 0.16-second gap on the clip clock even on slower hardware
      const targetRate = Math.min(1, Math.max(0.125, 140 / Math.max(data.ms, 1)));
      vid.playbackRate = warming.current ? targetRate : 0.75 * vid.playbackRate + 0.25 * targetRate;
      if (warming.current) {
        warming.current = false;
        setMessage("");
        void vid.play().then(() => {
          if (data.id === run.current) setPhase("playing");
        }).catch(() => {
          if (data.id === run.current) setPhase("paused");
        });
      } else if (vid.ended) {
        setPhase("complete");
      }
    };
    wk.onerror = () => {
      busy.current = false;
      video.current?.pause();
      setPhase("error");
      setMessage("couldn’t start the video detector. reload the page and try again.");
    };
    return () => {
      wk.terminate();
      if (upload.current) URL.revokeObjectURL(upload.current);
    };
  }, []);

  useEffect(() => {
    const cv = surface.current;
    if (!cv) return;
    const observer = new ResizeObserver(([{ contentRect }]) => {
      setSurfaceSize({ width: Math.round(contentRect.width), height: Math.round(contentRect.height) });
    });
    observer.observe(cv);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (surface.current) paint(surface.current, draw ? [draw.a, draw.b] : line, tracks, !!draw);
  }, [draw, line, tracks, surfaceSize]);

  const request = useCallback((t: number) => {
    const vid = video.current, ctx = capture.current, wk = worker.current;
    if (busy.current || !vid || vid.readyState < 2 || !ctx || !wk || t - last.current < 0.15) return;
    const side = inputSize[mode];
    if (ctx.canvas.width !== side || ctx.canvas.height !== side) {
      ctx.canvas.width = ctx.canvas.height = side;
    }
    ctx.drawImage(vid, 0, 0, side, side);
    const { data: rgba } = ctx.getImageData(0, 0, side, side);
    const job: Frame = {
      id: run.current, time: t, mode, rgba,
      forceWasm: new URLSearchParams(location.search).get("ep") === "wasm",
    };
    last.current = t;
    busy.current = true;
    wk.postMessage(job, [rgba.buffer]);
  }, [mode]);

  useEffect(() => {
    if (phase !== "playing") return;
    let token = 0;
    function tick() {
      const vid = video.current;
      if (vid) {
        if (!vid.paused && !vid.ended) request(vid.currentTime);
        setTime(vid.currentTime);
      }
      token = requestAnimationFrame(tick);
    }
    token = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(token);
  }, [phase, request]);

  function reset() {
    const vid = video.current;
    if (vid) {
      vid.pause();
      if (vid.readyState > 0 && vid.currentTime !== 0) vid.currentTime = 0;
    }
    run.current++;
    worker.current?.postMessage({ id: run.current, cancel: true });
    busy.current = false;
    warming.current = false;
    last.current = -Infinity;
    setEvents([]);
    setTracks([]);
    setTime(0);
    setPhase("idle");
    setMessage("");
    setBackend("");
    tracker.current = new Tracker();
    counter.current = null;
  }

  function choose(next: Source) {
    reset();
    if (upload.current && upload.current !== next.url) {
      URL.revokeObjectURL(upload.current);
      upload.current = null;
    }
    if (!next.bundled) upload.current = next.url;
    if (next.url !== src.url) setDuration(0);
    setSrc(next);
    setLine(next.line);
    setEditing(false);
    setDraw(null);
  }

  function play() {
    const vid = video.current;
    if (!vid || !duration || vid.readyState < 2) return;
    if (phase === "playing") {
      vid.pause();
      setPhase("paused");
      return;
    }
    if (phase === "preparing") {
      reset();
      return;
    }
    if (phase === "paused") {
      void vid.play().then(() => setPhase("playing")).catch(() => setPhase("paused"));
      return;
    }
    reset();
    counter.current = new Counter(line);
    warming.current = true;
    setMessage("starting the detector");
    setPhase("preparing");
    if (!vid.seeking) request(0);
  }

  function point(e: PointerEvent<HTMLCanvasElement>): Point {
    const r = e.currentTarget.getBoundingClientRect();
    const clamp = (v: number) => Math.min(1, Math.max(0, v));
    return [clamp((e.clientX - r.left) / r.width), clamp((e.clientY - r.top) / r.height)];
  }

  function snap(e: PointerEvent<HTMLCanvasElement>) {
    if (!editing || !e.isPrimary) return;
    const p = point(e);
    e.currentTarget.setPointerCapture(e.pointerId);
    setDraw(draw ? { a: draw.a, b: p, down: p } : { a: p, b: p, down: p });
  }

  function release(e: PointerEvent<HTMLCanvasElement>) {
    if (!editing || !e.isPrimary || !draw?.down) return;
    const p = point(e);
    if (Math.hypot(p[0] - draw.a[0], p[1] - draw.a[1]) < 0.025) {
      setDraw({ ...draw, b: p, down: null });
      return;
    }
    setLine([draw.a, p]);
    setDraw(null);
    setEditing(false);
  }

  const tallies = classes.map((_, cls) => [0, 1].map(d => events.filter(e => e.cls === cls && e.direction === d).length));
  function csv() {
    const rows = ["class,b_to_a,a_to_b,total", ...classes.map((c, i) => {
      const [back, forward] = tallies[i];
      return `${c},${back},${forward},${back + forward}`;
    })];
    const url = URL.createObjectURL(new Blob([rows.join("\n") + "\n"], { type: "text/csv" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "vehicle-counts.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const button = "min-h-10 rounded-md border border-line px-3 py-2 text-sm hover:border-acc disabled:opacity-50";
  const active = phase === "preparing" || phase === "playing";
  const runLabel = { idle: "start counting", preparing: "cancel", playing: "pause", paused: "resume",
    complete: "count again", error: "retry" }[phase];

  return (
    <section aria-label="vehicle counter" className="max-w-4xl space-y-5">
      <div>
        <Step n={1}>pick a traffic clip</Step>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {clips.map(clip => (
            <button key={clip.id} type="button" aria-pressed={src.bundled === clip.id} onClick={() => choose(sourceFor(clip))}
              className={`overflow-hidden rounded-md border bg-card text-left text-sm hover:border-acc ${src.bundled === clip.id ? "border-acc ring-1 ring-acc" : "border-line"}`}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={asset(clip.id, "jpg")} alt="" className="aspect-[16/7] w-full object-cover" width={320} height={180} />
              <span className="block px-2.5 py-2">{clip.name}</span>
            </button>
          ))}
        </div>
        <label className="mt-3 flex flex-wrap items-center gap-2 text-sm text-mute">
          or upload a video
          <input type="file" accept="video/*" className="max-w-full text-xs file:mr-2 file:rounded-md file:border file:border-line file:bg-card file:px-2.5 file:py-1.5 file:text-ink"
            onChange={e => {
              const file = e.target.files?.[0];
              if (file) choose({ url: URL.createObjectURL(file), label: file.name, line: uploadLine });
              e.target.value = "";
            }} />
        </label>
      </div>

      <div>
        <Step n={2}>choose a detector</Step>
        <div className="grid grid-cols-2 gap-2">
          {modes.map(m => (
            <button key={m.key} type="button" aria-pressed={mode === m.key} onClick={() => {
              if (mode !== m.key) {
                reset();
                setMode(m.key);
              }
            }} className={`rounded-md border bg-card p-3 text-left hover:border-acc ${mode === m.key ? "border-acc ring-1 ring-acc" : "border-line"}`}>
              <span className="flex flex-wrap items-center gap-2 text-sm font-medium">
                {m.name}
                {m.key === "tuned" && <span className="rounded bg-acc px-1.5 text-[11px] text-bg">best</span>}
              </span>
              <span className="block text-xs text-mute">{m.sub}</span>
            </button>
          ))}
        </div>
        <p className="mt-2 text-sm text-mute">{mode === "tuned"
          ? "looks for cars, buses, trucks and vans in road-camera footage."
          : "looks for cars, buses and trucks using a model trained on everyday photos."}</p>
      </div>

      <div>
        <Step n={3}>set the line and start</Step>
        <div className="overflow-hidden rounded-lg border border-line bg-card">
          <div className="relative mx-auto w-full bg-black" style={{ aspectRatio: ratio, maxWidth: `min(100%, ${65 * ratio}vh)` }}>
            <video key={src.url} ref={attachVideo} src={src.url} poster={src.poster} aria-label={src.label} muted playsInline preload="auto"
              className="absolute inset-0 h-full w-full"
              onLoadedMetadata={e => syncMetadata(e.currentTarget)}
              onCanPlay={e => syncMetadata(e.currentTarget)}
              onSeeked={() => { if (warming.current) request(0); }}
              onLoadedData={() => { if (warming.current) request(0); }}
              onEnded={() => {
                setTime(video.current?.duration ?? 0);
                if (!busy.current) setPhase("complete");
              }}
              onError={() => {
                setDuration(0);
                setPhase("error");
                setMessage("this video couldn’t be opened. try an mp4 or webm file.");
              }} />
            <canvas ref={surface} width={surfaceSize.width} height={surfaceSize.height} aria-label="vehicle boxes and counting line"
              className={`absolute inset-0 h-full w-full ${editing ? "touch-none cursor-crosshair" : "pointer-events-none"}`}
              onPointerDown={snap}
              onPointerMove={e => {
                if (editing && e.isPrimary && draw?.down) setDraw({ ...draw, b: point(e) });
              }}
              onPointerUp={release}
              onPointerCancel={() => setDraw(null)} />
            {message && (
              <div role="status" className="pointer-events-none absolute inset-0 grid place-items-center bg-black/45 p-3 text-center">
                <span className="rounded-md bg-black/85 px-3 py-2 text-sm text-white">{message}</span>
              </div>
            )}
          </div>
          <progress className="block h-1.5 w-full accent-[var(--acc)]" value={time} max={duration || 1} aria-label="video progress" />
          <div className="flex flex-wrap items-center gap-2 p-3">
            <button type="button" disabled={!duration || editing} onClick={play} className={`${button} border-ink bg-ink text-bg`}>
              {runLabel}
            </button>
            <button type="button" aria-pressed={editing} onClick={() => {
              if (!editing) reset();
              setDraw(null);
              setEditing(!editing);
            }} className={button}>{editing ? "cancel drawing" : "draw line"}</button>
            {editing && <button type="button" className={button} onClick={() => {
              setLine(src.line);
              setDraw(null);
              setEditing(false);
            }}>use preset line</button>}
            {(phase === "paused" || phase === "complete") &&
              <button type="button" className={button} onClick={reset}>rewind</button>}
            <span className="ml-auto font-mono text-xs text-mute">{clock(time)} / {clock(duration)}</span>
          </div>
        </div>
        <p className="mt-2 min-h-5 text-sm text-mute" aria-live="polite">
          {editing ? "drag across the road, or tap two points." : active && backend
            ? `counting on your ${backend}. playback slows if the detector needs more time.`
            : "use the preset line or draw one across the lanes you want to count."}
        </p>
      </div>

      <div className="rounded-md border border-line bg-card p-3 sm:p-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 font-serif text-xl">crossings
            <span className="font-mono text-base">{events.length}</span>
            <Tip label="about crossings">the bottom of a tracked box has to pass through the drawn segment. each id counts once.</Tip>
          </h3>
          <button type="button" onClick={csv} className={button}>download csv</button>
        </div>
        <table className="w-full text-sm">
          <thead className="text-mute"><tr>
            <th scope="col" className="py-1 text-left font-normal">vehicle</th>
            <th scope="col" className="text-right font-normal">a to b</th>
            <th scope="col" className="text-right font-normal">b to a</th>
            <th scope="col" className="text-right font-normal">total</th>
          </tr></thead>
          <tbody>
            {classes.map((name, i) => (
              <tr key={name} className="border-t border-line">
                <th scope="row" className="py-1.5 text-left font-normal">
                  <span className="mr-2 inline-block size-2 rounded-full border border-black/35" style={{ backgroundColor: colors[i] }} />
                  {name}{i === 2 && <> <Tip label="about truck labels">the traffic dataset uses a wider category that includes trucks and other vehicles.</Tip></>}
                </th>
                <td className="text-right font-mono">{tallies[i][1]}</td>
                <td className="text-right font-mono">{tallies[i][0]}</td>
                <td className="text-right font-mono">{tallies[i][0] + tallies[i][1]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
