"use client";

import { useState } from "react";

import { More, Tip } from "@/components/ui/tip";
import data from "@/lib/multimodal-sentiment/results.json";

type Stats = { n: number; accuracy: number; macro_f1: number };
type Row = Stats & { method: string; label: string; agree: Stats; disagree: Stats };
const rows: Row[] = data.rows;
const splits = [
  { key: "all", label: "all test posts" },
  { key: "agree", label: "models agree" },
  { key: "disagree", label: "models disagree" },
] as const;
const fmt = (n: number) => `${(100 * n).toFixed(1)}%`;

export function Results() {
  const [split, setSplit] = useState<(typeof splits)[number]["key"]>("all");
  if (!rows.length) return null;
  const stats = (row: Row) => split === "all" ? row : row[split];
  const equal = rows.find((row) => row.method === "late")!;
  const gate = rows.find((row) => row.method === "gate")!;
  const gap = 100 * (stats(gate).macro_f1 - stats(equal).macro_f1);
  const desc = gap >= 0.05 ? `scored ${gap.toFixed(1)} points higher than`
    : gap <= -0.05 ? `scored ${(-gap).toFixed(1)} points lower than` : "matched";
  return (
    <section className="mt-12" aria-labelledby="mvsa-results">
      <h2 id="mvsa-results" className="font-serif text-2xl">how did the models do?</h2>
      <div className="my-3 flex flex-wrap gap-2" role="group" aria-label="test posts to show">
        {splits.map((s) => (
          <button type="button" key={s.key} onClick={() => setSplit(s.key)} aria-pressed={s.key === split}
            className={`rounded-lg border px-3 py-2 text-sm ${s.key === split ? "border-acc text-acc" : "border-line"}`}>
            {s.label}
          </button>
        ))}
      </div>
      <div className="rounded-xl border border-line bg-card p-4 sm:p-5">
        <div className="mb-4 flex items-center gap-2 text-sm">
          <p>class-balanced score (macro-F1) <span className="text-mute">· {stats(gate).n} posts</span></p>
          <Tip>macro-F1 gives negative, neutral and positive the same weight. agreement here means the
            caption-only and photo-only models picked the same label.</Tip>
        </div>
        <ul className="grid gap-2.5">
          {rows.map((r) => (
            <li key={r.method} className="grid grid-cols-[minmax(0,7.5rem)_1fr_3.1rem] items-center gap-2 text-sm sm:grid-cols-[11rem_1fr_3.5rem]">
              <span>{r.label}</span>
              <div className="h-2 overflow-hidden rounded-full bg-line" aria-hidden>
                <div className={`h-full rounded-full ${r.method === "gate" ? "bg-acc" : "bg-mute/65"}`}
                  style={{ width: fmt(stats(r).macro_f1) }} />
              </div>
              <span className="text-right font-mono text-xs">{fmt(stats(r).macro_f1)}</span>
            </li>
          ))}
        </ul>
        <p className="mt-4 text-sm text-mute">for these posts, the combined model {desc} the equal-weight blend.</p>
      </div>
      <div className="mt-3 border-t border-line">
        <More title="full results for this group">
          <div className="overflow-x-auto">
            <table className="w-full text-left">
              <thead><tr className="border-b border-line">
                <th scope="col" className="py-2 pr-2">method</th>
                <th scope="col" className="px-2 text-right">accuracy</th>
                <th scope="col" className="px-2 text-right">macro-F1</th>
              </tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.method} className="border-b border-line/60">
                    <th scope="row" className="py-1.5 pr-2 font-normal">{r.label}</th>
                    <td className="px-2 text-right font-mono">{fmt(stats(r).accuracy)}</td>
                    <td className="px-2 text-right font-mono">{fmt(stats(r).macro_f1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </More>
      </div>
    </section>
  );
}
