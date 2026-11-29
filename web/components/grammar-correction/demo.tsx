"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import type { Edit, Span } from "@/lib/grammar-correction/edits";
import { inputLimit, type Job, type Method, type Reply } from "@/lib/grammar-correction/protocol";
import { Tip } from "@/components/ui/tip";

const samples = [
  ["spelling and verbs", "She go to school every day. I recieved your mesage yesterday."],
  ["articles and tense", "Yesterday, I bought a apple and two orange. He don't know when the meeting start."],
  ["already polished", "I finished my homework before dinner. The library opens at nine on Saturdays."],
];
const methods = [
  { id: "gated", label: "fix flagged sentences", short: "checks before making changes",
    detail: "the grammar model rewrites only sentences the word checker flags." },
  { id: "all", label: "fix every sentence", short: "checks the whole passage",
    detail: "the grammar model checks every sentence for changes, even when the word checker found nothing." },
] as const;
const button = "rounded-sm border border-line px-3 py-2 text-sm hover:border-acc focus-visible:outline-2 focus-visible:outline-acc disabled:cursor-not-allowed disabled:opacity-50";
type Decision = "accepted" | "rejected";
type Fix = Extract<Reply, { kind: "corrected" }>;
type Detection = Extract<Reply, { kind: "detected" }>;

function marked(text: string, marks: Span[]) {
  const parts: ReactNode[] = [];
  let start = 0;
  for (const mark of marks) {
    parts.push(text.slice(start, mark.start));
    parts.push(<span key={mark.start} className="underline decoration-dotted decoration-acc decoration-2 underline-offset-4">{text.slice(mark.start, mark.end)}</span>);
    start = mark.end;
  }
  return [...parts, text.slice(start)];
}

function reviewed(text: string, edits: Edit[], decisions: Record<number, Decision>) {
  const parts: ReactNode[] = [];
  let start = 0;
  for (const [i, edit] of edits.entries()) {
    parts.push(text.slice(start, edit.start));
    const decision = decisions[i];
    if (decision === "rejected") parts.push(edit.before);
    else if (decision === "accepted") parts.push(edit.after);
    else parts.push(
      <span key={i}>
        <del className="rounded-sm bg-red-500/20 text-ink">{edit.before}</del>
        <ins className="rounded-sm bg-emerald-500/25 text-ink underline-offset-4">{edit.after}</ins>
      </span>,
    );
    start = edit.end;
  }
  return [...parts, text.slice(start)];
}

export function Demo() {
  const [text, setText] = useState(samples[0][1]);
  const [method, setMethod] = useState<Method>("gated");
  const [detection, setDetection] = useState<Detection>();
  const [fix, setFix] = useState<Fix>();
  const [decisions, setDecisions] = useState<Record<number, Decision>>({});
  const [status, setStatus] = useState<{ action: Job["action"]; text: string }>();
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const worker = useRef<Worker | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const id = useRef(0);

  useEffect(() => {
    const w = new Worker(new URL("../../lib/grammar-correction/worker.ts", import.meta.url), { type: "module" });
    worker.current = w;
    w.onmessage = ({ data }: MessageEvent<Reply>) => {
      if (data.id !== id.current) return;
      if (data.kind === "status" || data.kind === "download") {
        const message = data.kind === "status" ? data.text
          : `downloading the ${data.model} ${data.pct}% (${Math.round(data.total / 1e6)} MB, first visit only)`;
        setStatus((old) => old?.action === "correct" && data.action === "detect" ? old
          : { action: data.action, text: message });
      } else if (data.kind === "error") {
        setStatus((old) => old?.action === data.action ? undefined : old);
        setError(data.text);
      } else if (data.kind === "detected") {
        setDetection(data);
        setStatus((old) => old?.action === "detect" ? undefined : old);
      } else {
        setFix(data);
        setStatus(undefined);
      }
    };
    w.onerror = () => {
      setStatus(undefined);
      setError("the browser could not start the checker. reload the page to try again.");
    };
    return () => {
      w.terminate();
      worker.current = null;
    };
  }, []);

  useEffect(() => {
    if (!text.trim()) return;
    const current = id.current;
    timer.current = window.setTimeout(() => {
      setStatus({ action: "detect", text: "checking your text…" });
      worker.current?.postMessage({
        id: current, action: "detect", method, text,
        forceWasm: new URLSearchParams(window.location.search).get("ep") === "wasm",
      } satisfies Job);
    }, 380);
    return () => window.clearTimeout(timer.current);
  }, [text, method]);

  function reset() {
    window.clearTimeout(timer.current);
    id.current++;
    setDetection(undefined);
    setFix(undefined);
    setDecisions({});
    setStatus(undefined);
    setError("");
    setCopied(false);
  }

  function update(value: string) {
    const next = value.slice(0, inputLimit);
    if (next === text) return;
    reset();
    setText(next);
  }

  function suggest() {
    window.clearTimeout(timer.current);
    setError("");
    setFix(undefined);
    setDecisions({});
    setCopied(false);
    setStatus({ action: "correct", text: "getting suggestions…" });
    worker.current?.postMessage({
      id: id.current, action: "correct", method, text,
      forceWasm: new URLSearchParams(window.location.search).get("ep") === "wasm",
    } satisfies Job);
  }

  function decide(i: number, value: Decision) {
    setCopied(false);
    setDecisions((old) => {
      const next = { ...old };
      if (next[i] === value) delete next[i];
      else next[i] = value;
      return next;
    });
  }

  async function copy() {
    let final = text;
    for (let i = (fix?.edits.length ?? 0) - 1; i >= 0; i--) {
      if (decisions[i] !== "accepted") continue;
      const edit = fix!.edits[i];
      final = final.slice(0, edit.start) + edit.after + final.slice(edit.end);
    }
    try {
      await navigator.clipboard.writeText(final);
      setCopied(true);
    } catch {
      setError("the browser could not copy the text.");
    }
  }

  const backend = fix?.backend ?? detection?.backend;
  const skipped = Math.max(fix?.skipped ?? 0, detection?.skipped ?? 0);
  return (
    <div className="space-y-8">
      <section aria-labelledby="gec-input">
        <h2 id="gec-input" className="font-serif text-2xl">1. enter your text</h2>
        <div className="my-3 flex flex-wrap items-center gap-2">
          {samples.map(([label, sample]) => (
            <button key={label} className={button} type="button" onClick={() => update(sample)}>{label}</button>
          ))}
          <label className={`${button} cursor-pointer focus-within:outline-2 focus-within:outline-acc`}>
            upload .txt
            <input type="file" accept=".txt,text/plain" className="sr-only" onChange={async (e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (!file) return;
              try {
                update(await file.slice(0, inputLimit * 4).text());
              } catch {
                setError("the file could not be read.");
              }
            }} />
          </label>
        </div>
        <textarea aria-labelledby="gec-input" value={text} maxLength={inputLimit}
          onChange={(e) => update(e.target.value)} spellCheck={false}
          placeholder="type or paste an english passage"
          className="block min-h-32 w-full resize-y rounded-sm border border-line bg-card p-4 text-base leading-7 focus-visible:outline-2 focus-visible:outline-acc" />
        <div className="mt-1 flex items-center gap-2 text-sm text-mute">
          <span className="font-mono">{text.length} / {inputLimit}</span>
          <Tip label="why is the passage limited?">the checker works sentence by sentence. a short passage keeps it responsive, especially on phones.</Tip>
        </div>
      </section>

      <section aria-labelledby="gec-method">
        <h2 id="gec-method" className="font-serif text-2xl">2. pick a method</h2>
        <div className="mt-3 grid grid-cols-2 gap-3">
          {methods.map((m) => (
            <button type="button" aria-pressed={method === m.id} key={m.id} onClick={() => {
              if (method === m.id) return;
              reset();
              setMethod(m.id);
            }} className={`rounded-sm border p-3 text-left hover:border-acc focus-visible:outline-2 focus-visible:outline-acc sm:p-4 ${method === m.id ? "border-acc bg-acc/10" : "border-line bg-card"}`}>
              <span className="block text-base">{m.label}</span>
              <span className="mt-1 block text-sm text-mute">{m.short}</span>
              {m.id === "gated" && <span className="mt-2 inline-block rounded-sm bg-acc px-1.5 py-0.5 text-xs text-bg">best</span>}
            </button>
          ))}
        </div>
        <div className="my-3 flex flex-wrap items-center justify-between gap-2">
          <p className="max-w-lg text-sm text-mute">{methods.find((m) => m.id === method)?.detail}</p>
          <button type="button" onClick={suggest} disabled={!text.trim() || status?.action === "correct"}
            className={`${button} border-acc bg-acc font-medium text-bg`}>fix it</button>
        </div>

        <div className="relative grid gap-px overflow-hidden rounded-sm border border-line bg-line md:grid-cols-2" aria-busy={!!status}>
          <div className="min-w-0 bg-card p-4">
            <div className="mb-2 flex items-center gap-2 text-sm text-mute">
              possible errors
              <Tip label="what does an underline mean?">the word checker flagged a possible mistake. a missing word can appear as an underline on a nearby word. sentence checking uses its own cutoff.</Tip>
            </div>
            <p className="min-h-20 whitespace-pre-wrap break-words leading-7">{text ? marked(text, detection?.marks ?? []) : "your text will appear here."}</p>
          </div>
          <div className="min-w-0 bg-card p-4">
            <p className="mb-2 text-sm text-mute">suggested changes</p>
            <p className="min-h-20 whitespace-pre-wrap break-words leading-7">{text ? reviewed(text, fix?.edits ?? [], decisions) : "suggestions will appear here."}</p>
          </div>
          {status && <div className="pointer-events-none absolute inset-x-0 bottom-0 flex justify-center bg-card/95 px-3 py-2 text-center text-sm shadow ring-1 ring-line" role="status">{status.text}</div>}
        </div>
        {error && <p className="mt-2 text-sm text-ink" role="alert">{error}</p>}
        {skipped > 0 && <p className="mt-2 text-sm text-mute" role="status">{skipped === 1 ? "one sentence was" : `${skipped} sentences were`} too long to check. split long sentences and try again.</p>}
        {backend && <p className="mt-2 text-sm text-mute">running on your {backend === "webgpu" ? "graphics processor" : "device’s CPU"}</p>}

        {fix && (fix.edits.length ? (
          <div className="mt-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="flex items-center gap-2 font-serif text-xl">
                review each edit
                <Tip label="where do the edit tags come from?">the site labels changes using simple rules. tags describe likely types of edit and can be wrong.</Tip>
              </h3>
              <button type="button" className={button} onClick={copy}>{copied ? "copied" : "copy with accepted edits"}</button>
            </div>
            <ol className="divide-y divide-line border-y border-line">
              {fix.edits.map((e, i) => (
                <li key={i} className="flex flex-wrap items-center justify-between gap-2 py-3">
                  <div className="min-w-0 flex-1 break-words">
                    <span className="block text-sm text-mute">{e.tag}</span>
                    {e.before.trim() && <del className="mr-2 decoration-red-600">{e.before.trim()}</del>}
                    {e.after.trim() && <ins className="decoration-emerald-600">{e.after.trim()}</ins>}
                  </div>
                  <div className="flex gap-2">
                    {(["accepted", "rejected"] as const).map((value) => (
                      <button className={`${button} ${decisions[i] === value ? "border-acc bg-acc/10" : ""}`}
                        type="button" key={value} aria-pressed={decisions[i] === value} onClick={() => decide(i, value)}>
                        {decisions[i] === value ? value : value === "accepted" ? "accept" : "reject"}
                      </button>
                    ))}
                  </div>
                </li>
              ))}
            </ol>
          </div>
        ) : (
          <p className="mt-3 text-sm text-mute" role="status">{fix.sent ? "the grammar model suggested no changes." : "no sentences were sent for correction."}</p>
        ))}
      </section>
    </div>
  );
}
