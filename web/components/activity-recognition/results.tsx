"use client";

import { useState } from "react";

import { More, Tip } from "@/components/ui/tip";
import { labels, percent } from "@/lib/activity-recognition/types";

type Score = { top1: number; top5: number; ms: number };
type MethodScore = Score & { n: number; per_class: number[]; confusion: number[][] };
export type Benchmark = {
  labels: string[];
  counts: { train: number; val: number; test: number };
  methods: Record<string, MethodScore>;
  frame_sweep: Record<string, Record<string, Score>>;
  best: string;
};

const names: Record<string, string> = {
  frame: "one frame at a time",
  vote: "frame voting",
  mean: "average",
  gru: "sequence",
  transformer: "attention",
  clip: "CLIP without training",
  videomae: "VideoMAE reference",
};

const ordered = Object.keys(names);
const displayed = ["vote", "mean", "gru", "transformer", "clip", "videomae"];
const labelFor = (key: string) => names[key] ?? key.replaceAll("_", " ");
const actionNames: Record<string, string> = {
  golf: labels[3], pullup: labels[4], pushup: labels[5], ride_bike: labels[6], shoot_ball: labels[7],
};
const nameForAction = (key: string) => actionNames[key] ?? key.replaceAll("_", " ");

function Full({ data, subset }: { data: Benchmark; subset: string[] }) {
  const [selected, setSelected] = useState(data.best);
  const info = data.methods[selected];
  return (
    <>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[32rem] text-left">
          <caption className="sr-only">test accuracy and latency by method</caption>
          <thead className="border-b border-line text-ink">
            <tr>
              <th scope="col" className="py-2 font-medium">method</th>
              <th scope="col" className="py-2 font-medium">top 1</th>
              <th scope="col" className="py-2 font-medium">top 5</th>
              <th scope="col" className="py-2 font-medium">time (ms)</th>
              <th scope="col" className="py-2 font-medium">items</th>
            </tr>
          </thead>
          <tbody>
            {ordered.map((key) => {
              const row = data.methods[key];
              if (!row) return null;
              return (
                <tr key={key} className="border-b border-line/70">
                  <th scope="row" className="py-1.5 pr-2 text-ink font-normal">{labelFor(key)}</th>
                  <td className="py-1.5 font-mono">{percent(row.top1)}</td>
                  <td className="py-1.5 font-mono">{percent(row.top5)}</td>
                  <td className="py-1.5 font-mono">{row.ms.toFixed(1)}</td>
                  <td className="py-1.5 font-mono">{row.n.toLocaleString("en-US")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="max-w-2xl pt-1">
        the single-frame row counts individual frames. the other rows count clips.
        times are measured after warm-up on decoded inputs.
      </p>

      <h3 className="flex items-center gap-2 pt-5 font-serif text-xl text-ink">
        accuracy by action
        <Tip label="about the confusion table">
          each row shows which predictions a real action got. the diagonal counts the correct calls.
        </Tip>
      </h3>
      <label className="inline-flex items-center gap-3">
        method
        <select className="rounded-md border border-line bg-card px-3 py-1.5 text-ink"
          value={selected} onChange={(e) => setSelected(e.target.value)}>
          {subset.map((method) => <option key={method} value={method}>{labelFor(method)}</option>)}
        </select>
      </label>
      {info && (
        <div className="overflow-x-auto">
          <table className="min-w-[52rem] text-left">
            <caption className="sr-only">actual action by predicted action, with per-action accuracy</caption>
            <thead>
              <tr className="border-b border-line text-ink">
                <th scope="col" className="py-2 pr-2 font-medium">actual action</th>
                <th scope="col" className="py-2 pr-2 font-medium">correct</th>
                {data.labels.map((name) => <th scope="col" key={name} className="px-2 py-2 text-center font-medium">{nameForAction(name)}</th>)}
              </tr>
            </thead>
            <tbody>
              {data.labels.map((action, i) => (
                <tr key={action} className="border-b border-line/70">
                  <th scope="row" className="py-2 pr-2 font-normal text-ink">{nameForAction(action)}</th>
                  <td className="py-2 pr-2 font-mono">{percent(info.per_class[i])}</td>
                  {info.confusion[i].map((val, j) => (
                    <td key={j} className={`px-2 py-2 text-center font-mono ${i === j ? "bg-acc/15 text-ink" : ""}`}>
                      {val}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function Sweep({ rows }: { rows: Benchmark["frame_sweep"] }) {
  const methods = ["vote", "mean", "gru", "transformer"].filter((key) => Object.hasOwn(rows, key));
  const sizes = Array.from(new Set(methods.flatMap((key) => Object.keys(rows[key])))).sort((a, b) => Number(a) - Number(b));
  if (!methods.length) return null;
  return (
    <>
      <p>accuracy and warm prediction time as more frames from each clip are shown.</p>
      <div className="overflow-x-auto">
        <table className="min-w-[42rem] text-left">
          <caption className="sr-only">accuracy and time by method and number of frames sampled</caption>
          <thead className="border-b border-line text-ink">
            <tr>
              <th scope="col" className="py-2 pr-4 font-medium">frames</th>
              {methods.map((method) => <th scope="col" key={method} className="py-2 pr-4 font-medium">{labelFor(method)}</th>)}
            </tr>
          </thead>
          <tbody>
            {sizes.map((size) => (
              <tr key={size} className="border-b border-line/70">
                <th scope="row" className="py-1.5 pr-4 font-mono font-normal">{size}</th>
                {methods.map((method) => {
                  const row = rows[method][size];
                  return <td key={method} className="py-1.5 pr-4 font-mono">
                    {row ? <>{percent(row.top1)} <span className="text-xs">({row.ms.toFixed(1)} ms)</span></> : "–"}
                  </td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export function Results({ data }: { data: Benchmark }) {
  const [metric, setMetric] = useState<"top1" | "top5">("top1");
  const subset = displayed.filter((key) => Object.hasOwn(data.methods, key));
  const bestScore = Math.max(...subset.map((key) => data.methods[key][metric]));
  const leaders = subset.filter((key) => data.methods[key][metric] === bestScore);

  return (
    <section className="mt-14">
      <h2 className="font-serif text-3xl tracking-tight">how well does it work?</h2>
      <p className="mt-2 flex max-w-2xl items-center gap-2 text-sm text-mute">
        {data.counts.test} held-out HMDB51 clips across {data.labels.length} actions.
        <Tip label="about the test set">the test clips come from the first official HMDB51 split and were held out from training.</Tip>
      </p>
      <div className="mt-4 flex items-center gap-2">
        <div role="group" aria-label="accuracy measure" className="inline-flex overflow-hidden rounded-md border border-line text-sm">
          {([["top1", "first guess"], ["top5", "best five guesses"]] as const).map(([key, title]) => (
            <button type="button" key={key} aria-pressed={metric === key} onClick={() => setMetric(key)}
              className={`min-h-10 px-3 ${metric === key ? "bg-ink text-bg" : "bg-card hover:text-acc"}`}>
              {title}
            </button>
          ))}
        </div>
        <Tip label="about accuracy">first guess counts only the highest scoring action. best five guesses counts a match anywhere in the first five.</Tip>
      </div>
      <ul className="mt-5 max-w-2xl space-y-2">
        {subset.map((key) => {
          const score = data.methods[key][metric];
          return (
            <li key={key} className="grid grid-cols-[8rem_minmax(0,1fr)_3.5rem] items-center gap-2 text-sm sm:grid-cols-[11rem_minmax(0,1fr)_3.5rem]">
              <span className={key === data.best ? "text-acc" : ""}>{labelFor(key)}</span>
              <div className="h-3 overflow-hidden rounded-sm bg-line" aria-hidden="true">
                <div className={`h-full rounded-sm ${key === data.best ? "bg-acc" : "bg-mute/75"}`} style={{ width: percent(score) }} />
              </div>
              <span className="text-right font-mono text-xs">{percent(score)}</span>
            </li>
          );
        })}
      </ul>
      {leaders.length > 0 && (
        <p className="mt-4 max-w-2xl text-sm">
          {leaders.length === 1 ? `${labelFor(leaders[0])} led` : `${leaders.length} methods tied`} at {percent(bestScore)}.
          {" "}{labelFor(data.best)} is the demo default because it led on the separate validation set.
        </p>
      )}
      <div className="mt-5 border-t border-line">
        <More title="full scores and mistakes by action"><Full data={data} subset={subset} /></More>
        <More title="what changes with more frames?"><Sweep rows={data.frame_sweep} /></More>
      </div>
    </section>
  );
}
