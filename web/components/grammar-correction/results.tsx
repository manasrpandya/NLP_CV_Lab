"use client";

import { useState } from "react";
import { More, Tip } from "@/components/ui/tip";
import data from "@/lib/grammar-correction/data.json";

const labels = {
  copy: "keep the original",
  rules: "spelling and rules",
  pretrained: "pretrained T5",
  tuned: "fine-tuned T5",
  gated: "fine-tuned T5 with word checker",
};

type Score = { p: number; r: number; f05: number };
type Run = Score & { clean: number; clean_changed: number; overcorrection: number; gleu: { mean: number }; types: Record<string, Score> };
type Runs = Record<keyof typeof labels, Run>;
const { methods: runs, detector } = data as { methods: Partial<Runs>; detector?: Score };
const methods = Object.keys(labels) as (keyof Runs)[];
const labelText = ["matched fixes", "readability", "changes to clean text"];
const explanations = [
  "F₀.₅ on BEA-2019 gives more weight to accurate suggestions than to finding every edit.",
  "GLEU compares the output with human rewrites on JFLEG. higher is better.",
  "the share of sentences with no annotated errors that the method changed. lower is better.",
];
const pct = (score: number) => `${(score * 100).toFixed(1)}%`;

export function Results() {
  const [metric, setMetric] = useState(0);
  if (!runs.gated || !runs.tuned) return null;
  const measure = (r: Run) => metric === 0 ? r.f05 : metric === 1 ? r.gleu.mean : r.overcorrection;
  const max = Math.max(0.1, ...methods.map((m) => runs[m] ? measure(runs[m]!) : 0));
  const types = Array.from(new Set(methods.flatMap((m) => Object.keys(runs[m]?.types ?? {})))).sort();
  const precision = (runs.gated.p - runs.tuned.p) * 100;
  const changed = runs.tuned.clean_changed - runs.gated.clean_changed;
  const takeaway = `the word checker ${precision >= 0 ? "increased" : "decreased"} edit precision by ${Math.abs(precision).toFixed(1)} points and kept ${changed} more clean sentences unchanged.`;

  return (
    <section className="mt-14">
      <h2 className="font-serif text-3xl tracking-tight">how well did it work?</h2>
      <p className="mb-4 mt-2 flex items-center gap-2 text-sm text-mute">
        {takeaway}
        <Tip label="what is edit precision?">edit precision is the share of suggested edits that match a human annotation in BEA-2019.</Tip>
      </p>
      {detector && <p className="mb-4 flex items-center gap-2 text-sm text-mute">
        the word checker scored {pct(detector.f05)} on finding possible errors.
        <Tip label="how is the word checker scored?">this is token F₀.₅ on BEA-2019. it weighs accurate underlines more heavily than finding every affected word.</Tip>
      </p>}
      <div className="flex flex-wrap items-center gap-2">
        {labelText.map((label, i) => (
          <button key={label} type="button" aria-pressed={metric === i} onClick={() => setMetric(i)}
            className={`rounded-sm border px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-acc ${metric === i ? "border-acc bg-acc/10 text-ink" : "border-line text-mute hover:border-acc"}`}>{label}</button>
        ))}
        <Tip label="what does this measure?">{explanations[metric]}</Tip>
      </div>
      <dl className="my-4 space-y-2 rounded-sm border border-line bg-card p-4">
        {methods.map((m) => {
          const run = runs[m];
          if (!run) return null;
          const value = measure(run);
          return (
            <div key={m} className="grid grid-cols-[minmax(7rem,2fr)_minmax(3rem,3fr)_4.3rem] items-center gap-2 text-sm sm:gap-4">
              <dt>{labels[m]}</dt>
              <dd aria-hidden="true" className="h-2.5 bg-line">
                <div className={`h-full ${m === "gated" ? "bg-acc" : "bg-mute"}`} style={{ width: `${(value / max) * 100}%` }} />
              </dd>
              <dd className="text-right font-mono">{pct(value)}</dd>
            </div>
          );
        })}
      </dl>
      <div className="border-t border-line">
        <More title="full scores">
          <div className="overflow-x-auto">
            <table className="w-full whitespace-nowrap text-left tabular-nums">
              <thead><tr className="border-b border-line">
                {["method", "precision", "recall", "F₀.₅", "GLEU", "clean changed"].map((h) => <th key={h} className="px-2 py-2 font-medium">{h}</th>)}
              </tr></thead>
              <tbody>
                {methods.map((m) => {
                  const r = runs[m];
                  return r && <tr key={m} className="border-b border-line/60">
                    <th scope="row" className="px-2 py-2 font-normal">{labels[m]}</th>
                    {[pct(r.p), pct(r.r), pct(r.f05), pct(r.gleu.mean), `${r.clean_changed} / ${r.clean}`].map((x, i) => <td key={i} className="px-2 py-2">{x}</td>)}
                  </tr>;
                })}
              </tbody>
            </table>
          </div>
        </More>
        <More title="scores by error type">
          <p>each cell gives precision / recall / F₀.₅ on BEA-2019. a dash means there were no edits of that type to score.</p>
          <div className="overflow-x-auto">
            <table className="w-full whitespace-nowrap text-left tabular-nums">
              <thead><tr className="border-b border-line">
                <th className="px-2 py-2 font-medium">type</th>
                {methods.slice(1).map((m) => <th key={m} className="px-2 py-2 font-medium">{labels[m]}</th>)}
              </tr></thead>
              <tbody>
                {types.map((type) => <tr key={type} className="border-b border-line/60">
                  <th scope="row" className="px-2 py-2 font-normal">{type}</th>
                  {methods.slice(1).map((m) => {
                    const r = runs[m]?.types[type];
                    return <td className="px-2 py-2" key={m}>{r ? [r.p, r.r, r.f05].map(pct).join(" / ") : "–"}</td>;
                  })}
                </tr>)}
              </tbody>
            </table>
          </div>
        </More>
      </div>
    </section>
  );
}
