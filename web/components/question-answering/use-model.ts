"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export type pr = { loaded: number; total: number };
export type mstate = {
  phase: "loading" | "ready" | "error";
  reader: pr;
  search: pr;
  index: pr;
  backend: string;
  msg?: string;
};

export type ans = {
  mode: "one" | "doc";
  found: boolean;
  conf: number;
  pa: number;
  d: number;
  word: string;
  ms: number;
  answer: { t: string; a: number; b: number } | null;
  alts: { t: string; a: number; b: number }[];
  chunks?: { rank: number; a: number; b: number; d: number; ans: string; used: boolean }[];
  nchunks?: number;
};

const z = { loaded: 0, total: 0 };

// thin promise wrapper around the inference worker. the reader loads at once, the search model only when the
// first whole-document question comes in
export function useModel() {
  const w = useRef<Worker | null>(null);
  const pend = useRef(new Map<number, { ok: (a: ans) => void; no: (e: Error) => void }>());
  const nid = useRef(0);
  const [st, setSt] = useState<mstate>({ phase: "loading", reader: z, search: z, index: z, backend: "" });

  useEffect(() => {
    const wk = new Worker(new URL("../../lib/question-answering/worker.ts", import.meta.url), { type: "module" });
    const pd = pend.current;
    // ?ep=wasm forces the cpu backend (webgpu hangs on headless software adapters)
    const wasm = new URLSearchParams(location.search).get("ep") === "wasm";
    wk.onmessage = (e) => {
      const m = e.data;
      if (m.type === "progress") setSt((s) => ({ ...s, [m.what]: { loaded: m.loaded, total: m.total } }));
      else if (m.type === "index") setSt((s) => ({ ...s, index: { loaded: m.done, total: m.total } }));
      else if (m.type === "ready") setSt((s) => ({ ...s, phase: "ready", backend: m.backend }));
      else if (m.type === "answer") {
        pd.get(m.id)?.ok(m);
        pd.delete(m.id);
      } else if (m.type === "error") {
        if (pd.has(m.id)) {
          pd.get(m.id)!.no(new Error(m.msg));
          pd.delete(m.id);
        } else setSt((s) => ({ ...s, phase: "error", msg: m.msg }));
      }
    };
    wk.onerror = (e) => {
      console.warn(e.message);
      setSt((s) => ({ ...s, phase: "error", msg: "your browser couldn't start the model. try reloading the page, or another browser." }));
    };
    wk.postMessage({ type: "load", wasm });
    w.current = wk;
    return () => {
      wk.terminate();
      pd.clear();
    };
  }, []);

  const ask = useCallback(
    (q: string, text: string, mode: "one" | "doc") =>
      new Promise<ans>((ok, no) => {
        const id = ++nid.current;
        pend.current.set(id, { ok, no });
        w.current?.postMessage({ type: "ask", id, q, text, mode });
      }),
    [],
  );

  return { st, ask };
}
