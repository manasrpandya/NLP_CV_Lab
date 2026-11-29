"use client";

import { useState } from "react";
import { More, Tip } from "@/components/ui/tip";
import data from "@/lib/vehicle-counting/results.json";

const labels = { motion: "motion + blobs", coco: "general-purpose", tuned: "traffic-trained" };
const methods = ["motion", "coco", "tuned"] as const;
const classes = ["car", "bus", "truck", "van"] as const;

export function Results() {
  const [view, setView] = useState<"ap" | "mae">("ap");
  const max = view === "ap" ? 1 : Math.max(1, ...methods.map(k => data.methods[k].mae));
  const best = methods.reduce((prev, k) => (view === "ap"
    ? data.methods[k].ap > data.methods[prev].ap : data.methods[k].mae < data.methods[prev].mae) ? k : prev);
  const fmt = (n: number) => view === "ap" ? `${(100 * n).toFixed(1)}%` : n.toFixed(2);

  return (
    <section className="mt-14 max-w-4xl">
      <h2 className="font-serif text-3xl">how well did it count?</h2>
      <p className="mt-2 max-w-2xl text-sm text-mute">we checked each method against hand-labelled vehicles
        and crossings in the four clips above.</p>
      <div className="mb-3 mt-4 flex flex-wrap items-center gap-2">
        {([["ap", "finding vehicles"], ["mae", "counting crossings"]] as const).map(([key, label]) =>
          <button key={key} type="button" aria-pressed={view === key} onClick={() => setView(key)}
            className={`rounded-md border border-line px-3 py-2 text-sm ${view === key ? "bg-ink text-bg" : "bg-card hover:border-acc"}`}>
            {label}
          </button>
        )}
        <Tip label={view === "ap" ? "about detection scores" : "about count error"}>
          {view === "ap"
            ? "mean average precision combines how many boxes are correct and how many vehicles are found, across four types and ten overlap requirements. higher is better."
            : "mean absolute error is the average number of vehicles by which each clip’s total was off. lower is better."}
        </Tip>
      </div>
      <div className="space-y-3 rounded-md border border-line bg-card p-4">
        {methods.map(k => (
          <div key={k} className="grid grid-cols-[minmax(7rem,10rem)_1fr_3.5rem] items-center gap-2 text-xs sm:text-sm">
            <span>{labels[k]}</span>
            <div className="h-2.5 overflow-hidden rounded-full bg-line" aria-hidden="true">
              <div className={`h-full rounded-full ${k === best ? "bg-acc" : "bg-mute"}`}
                style={{ width: `${100 * data.methods[k][view] / max}%` }} />
            </div>
            <span className="text-right font-mono">{fmt(data.methods[k][view])}</span>
          </div>
        ))}
      </div>
      <p className="my-3 text-sm text-mute">
        {view === "ap" ? `the ${labels[best]} method scored highest across the four vehicle types.`
          : `the ${labels[best]} method came closest to the hand count. its total was off by ${data.methods[best].mae.toFixed(2)} vehicles per clip on average.`}
      </p>
      <div className="border-t border-line">
        <More title="detection scores for each vehicle type">
          <p>each cell shows average precision at 50% overlap, then the average over stricter overlaps up to 95%.
            the original detector has no van label. truck uses the dataset’s broader other-vehicle label.</p>
          <div className="overflow-x-auto">
            <table className="w-full whitespace-nowrap text-left text-xs">
              <thead><tr className="border-b border-line">
                <th scope="col" className="py-2 pr-3">method</th>
                {classes.map(c => <th scope="col" key={c} className="px-2">{c}</th>)}
              </tr></thead>
              <tbody>{methods.map(k => (
                <tr key={k} className="border-b border-line">
                  <th scope="row" className="py-2 pr-3 font-normal">{labels[k]}</th>
                  {classes.map(c => <td key={c} className="px-2 font-mono">
                    {data.methods[k].classes[c].map(n => (n * 100).toFixed(1)).join(" / ")}
                  </td>)}
                </tr>
              ))}</tbody>
            </table>
          </div>
        </More>
        <More title="counts for each clip">
          <div className="overflow-x-auto">
            <table className="w-full whitespace-nowrap text-left text-xs">
              <thead><tr className="border-b border-line">
                <th scope="col" className="py-2 pr-3">clip</th>
                <th scope="col" className="px-2">hand count</th>
                {methods.map(k => <th scope="col" key={k} className="px-2">{labels[k]}</th>)}
              </tr></thead>
              <tbody>{Object.entries(data.sequences).map(([seq, d]) => (
                <tr key={seq} className="border-b border-line">
                  <th scope="row" className="py-2 pr-3 font-normal">{seq} ({d.weather})</th>
                  <td className="px-2 font-mono">{d.ref}</td>
                  {methods.map(k => <td key={k} className="px-2 font-mono">{d.pred[k]}</td>)}
                </tr>
              ))}</tbody>
            </table>
          </div>
        </More>
      </div>
    </section>
  );
}
