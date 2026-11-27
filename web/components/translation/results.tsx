"use client";

import { useState } from "react";
import { More, Tip } from "@/components/ui/tip";
import data from "@/lib/translation/results.json";

type Split = "test" | "flores";
type Score = { bleu: number; chrf: number; ratio: number; ms: number; n: number; batch: number };
type Result = { kind: string; device: string; sets: Record<Split, Score> };
const rows: Result[] = data;
const names: Record<string, string> = {
  gru: "attention GRU",
  transformer: "scratch transformer",
  marian: "original Marian",
  tuned: "our model",
  nllb: "NLLB reference",
};

const f = (x: number, digits = 1) => x.toFixed(digits);

export function Results() {
  const [split, setSplit] = useState<Split>("test");
  if (!rows.length) return null;
  const sorted = [...rows].sort((a, b) => b.sets[split].chrf - a.sets[split].chrf);
  return (
    <section className="mt-14 space-y-4">
      <h2 className="font-serif text-3xl">how the models scored</h2>
      <p className="text-sm text-mute">
        we compared model output with human translations. higher chrF++ means more overlap.
        <Tip>chrF++ compares short runs of characters and words. it gives some credit when a translation uses a different form of the right word.</Tip>
      </p>
      <div className="flex flex-wrap gap-2">
        {(["test", "flores"] as const).map((key) => (
          <button key={key} type="button" aria-pressed={split === key} onClick={() => setSplit(key)}
            className={`rounded border px-3 py-1.5 text-sm ${split === key ? "border-acc bg-acc/10 text-acc" : "border-line"}`}>
            {key === "test" ? "IIT Bombay" : "FLORES-200"}
          </button>
        ))}
      </div>
      <p className="text-sm">
        {names[sorted[0].kind]} scored highest on this set.{" "}
        {split === "flores" ? "the models were evaluated on a different collection of sentences from their training set."
          : "these IIT Bombay test sentences were held out from training."}
      </p>
      <div className="max-w-2xl space-y-2">
        {rows.map((r) => (
          <div key={r.kind} className="grid grid-cols-[minmax(0,8rem)_1fr_3rem] items-center gap-2 text-sm sm:grid-cols-[10rem_1fr_3rem]">
            <span>{names[r.kind]}</span>
            <div className="h-2 overflow-hidden rounded bg-line" aria-hidden="true">
              <div className={`h-full rounded ${r.kind === "tuned" ? "bg-acc" : "bg-mute"}`}
                style={{ width: `${r.sets[split].chrf}%` }} />
            </div>
            <span className="text-right font-mono">{f(r.sets[split].chrf)}</span>
          </div>
        ))}
      </div>
      <div className="border-t border-line">
        <More title="full scores and speed">
          <p>
            BLEU counts exact phrase matches. length ratio divides output words by reference words.
            speed is elapsed model time per sentence during batched decoding. the CPU runs shared the machine with other jobs.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full whitespace-nowrap text-left">
              <thead><tr className="border-b border-line">
                {["model", "BLEU", "chrF++", "length", "ms / sentence", "device", "sentences"].map((x) => (
                  <th key={x} className="px-2 py-1 font-medium">{x}</th>
                ))}
              </tr></thead>
              <tbody>
                {rows.map(({ kind, device, sets }) => {
                  const s = sets[split];
                  return <tr key={kind} className="border-b border-line">
                    <th className="px-2 py-1 font-medium">{names[kind]}</th>
                    <td className="px-2 font-mono">{f(s.bleu)}</td><td className="px-2 font-mono">{f(s.chrf)}</td>
                    <td className="px-2 font-mono">{f(s.ratio, 2)}</td><td className="px-2 font-mono">{f(s.ms)}</td>
                    <td className="px-2">{device === "cuda" ? "GPU" : "CPU"}</td>
                    <td className="px-2 font-mono">{s.n}</td>
                  </tr>;
                })}
              </tbody>
            </table>
          </div>
        </More>
      </div>
    </section>
  );
}
