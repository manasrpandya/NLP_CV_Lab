"use client";

import { useState } from "react";
import { More, Tip } from "@/components/ui/tip";
import bench from "@/lib/table-extraction/bench.json";

const percent = (n: number) => `${(100 * n).toFixed(1)}%`;
const names = { morphology: "ruled lines", transformer: "table transformer" };
const ap = "average precision rewards finding more tables with fewer false alarms. the overlap setting controls how tightly a box has to match.";
const teds = "tree edit distance similarity for the grid. one hundred percent means the rows, cells, and merged spans match the reference.";
const cell = "the percentage of nonblank reference cells with the right position, span and text. missing cells count as errors.";

export function Results() {
  const [metric, setMetric] = useState<"ap50" | "ap75">("ap50");
  const all = bench.structure.all;
  return (
    <section className="mt-12 max-w-2xl">
      <h2 className="mb-2 font-serif text-xl">how it did on test pages</h2>
      <p className="mb-4 text-sm text-mute">
        the transformer found tables without vertical borders that the ruled-line method missed.
      </p>
      <div className="flex flex-wrap items-center gap-2 text-sm">
        {([["ap50", "50% overlap"], ["ap75", "75% overlap"]] as const).map(([key, label]) =>
          <button key={key} type="button" aria-pressed={metric === key} onClick={() => setMetric(key)}
            className={`rounded-md border px-3 py-1.5 hover:border-acc ${metric === key ? "border-acc bg-acc/10" : "border-line"}`}>
            {label}
          </button>)}
        <Tip>{ap}</Tip>
      </div>
      <div className="mt-4 space-y-3 rounded-md border border-line bg-card p-3 sm:p-4">
        {(["transformer", "morphology"] as const).map(key => {
          const value = bench.detection[key][metric];
          return <div key={key}>
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-sm">
              <span>{names[key]}</span><span className="font-mono">{percent(value)}</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-line" aria-hidden="true">
              <div className={`h-full rounded-full ${key === "transformer" ? "bg-acc" : "bg-mute"}`}
                style={{ width: percent(value) }} />
            </div>
          </div>;
        })}
      </div>
      <div className="my-4 text-sm text-mute">
        on cropped tables, the grid scored {percent(all.teds_merged)} <Tip>{teds}</Tip> and
        the full cell text matched {percent(all.cell_accuracy)} of the time. <Tip>{cell}</Tip>
      </div>
      <div className="border-t border-line">
        <More title="full test scores">
          <p>the detection sample has {bench.tables} tables across {bench.pages} PubTables-1M pages.
            the grid and text scores use {all.tables} separate test crops.</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left">
              <thead><tr><th scope="col">test crops</th><th scope="col">grid score <Tip>{teds}</Tip></th>
                <th scope="col">cell exact <Tip>{cell}</Tip></th></tr></thead>
              <tbody>
                {Object.entries(bench.structure).map(([name, row]) => <tr key={name} className="border-t border-line">
                  <th scope="row" className="py-2 font-normal">{name}</th>
                  <td className="font-mono">{percent(row.teds_merged)}</td>
                  <td className="font-mono">{percent(row.cell_accuracy)}</td>
                </tr>)}
              </tbody>
            </table>
          </div>
        </More>
      </div>
    </section>
  );
}
