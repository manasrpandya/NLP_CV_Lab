"use client";

import { useState } from "react";
import { More, Tip } from "@/components/ui/tip";
import metrics from "@/lib/product-recognition/results.json";

const methods = { zero: "match words", probe: "learned labels", mobile: "compact model" };
const titles = { template: "label template", title: "raw title writer", blip: "BLIP", guarded: "title shown in demo" };
const fields = { category: "category", type: "product type", colour: "colour", gender: "audience", usage: "use" };
type Field = keyof typeof fields;
const labels = Object.keys(fields) as Field[];
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

export function Results() {
  const [field, setField] = useState<Field>("type");
  return (
    <section className="mt-14" aria-labelledby="product-results">
      <h2 className="font-serif text-2xl" id="product-results">how well did it work?</h2>
      <p className="mt-2 max-w-2xl text-sm text-mute">
        learned labels got the exact product type right on {pct(metrics.recognition.probe.type.top1)} of the test photos.
        colour was harder, especially when an item had several colours.
      </p>
      <div aria-label="which label to compare" role="group" className="my-4 flex flex-wrap gap-2">
        {labels.map((key) => (
          <button type="button" key={key} aria-pressed={field === key} onClick={() => setField(key)}
            className={`cursor-pointer border px-2.5 py-1 text-sm hover:border-acc ${field === key ? "border-acc bg-acc/8" : "border-line"}`}>
            {fields[key]}
          </button>
        ))}
        <Tip label="what is exact label accuracy?">accuracy is the share of held-out photos for which the highest-scoring label matched the catalogue.</Tip>
      </div>
      <div className="mb-5 grid max-w-xl gap-3">
        {Object.entries(metrics.recognition).map(([key, groups]) => (
          <div className="grid grid-cols-[8rem_1fr_3.5rem] items-center gap-2 text-sm" key={key}>
            <span>{methods[key as keyof typeof methods]}</span>
            <div className="h-2 bg-acc/12" aria-hidden="true">
              <div className="h-full bg-acc" style={{ width: pct(groups[field].top1) }} />
            </div>
            <span className="text-right font-mono text-xs">{pct(groups[field].top1)}</span>
          </div>
        ))}
      </div>
      <div className="border-t border-line">
        <More title="all recognition scores">
          <p>each cell shows accuracy for the highest-scoring label and for the first five guesses. fields with five or fewer labels always reach 100% in the second number.</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left">
              <thead><tr><th scope="col">method</th>{labels.map((k) => <th key={k} scope="col" className="p-2">{fields[k]}</th>)}</tr></thead>
              <tbody>
                {Object.entries(metrics.recognition).map(([key, groups]) => (
                  <tr key={key} className="border-t border-line">
                    <th scope="row" className="font-normal">{methods[key as keyof typeof methods]}</th>
                    {labels.map((k) => <td key={k} className="whitespace-nowrap p-2 font-mono text-xs">{pct(groups[k].top1)} / {pct(groups[k].top5)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </More>
        <More title="search and writing scores">
          <p>
            among test photos with a matching type and colour in the browser catalogue, {pct(metrics.retrieval.demo["hit@4"])}
            {" "}found a match in the first four. those four recovered {pct(metrics.retrieval.demo["recall@4"])} of all matching catalogue items on average.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left">
              <thead><tr><th scope="col">method</th><th className="p-2" scope="col">BLEU</th><th className="p-2" scope="col">CIDEr</th><th className="p-2" scope="col">contradiction</th></tr></thead>
              <tbody>
                {Object.entries(metrics.titles).map(([key, row]) => (
                  <tr key={key} className="border-t border-line">
                    <th scope="row" className="font-normal">{titles[key as keyof typeof titles]}</th>
                    <td className="p-2 font-mono text-xs">{row.bleu.toFixed(1)}</td>
                    <td className="p-2 font-mono text-xs">{row.cider.toFixed(2)}</td>
                    <td className="p-2 font-mono text-xs">{pct(row.contradiction)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>BLEU and CIDEr measure phrase overlap with the original titles. a contradiction is a recognised type, colour or audience word that disagrees with a predicted label.</p>
        </More>
      </div>
    </section>
  );
}
