"use client";

import { useState } from "react";
import { More, Tip } from "@/components/ui/tip";
import results from "@/lib/vqa/results.json";

const methods = [
  ["prior", "question prior"], ["clip", "CLIP + our head"], ["vilt", "ViLT"],
  ["blip", "BLIP"], ["smol", "SmolVLM"],
] as const;
const splits = {
  overall: "all questions",
  "yes/no": "yes/no",
  number: "number",
  other: "other",
  vizwiz: "VizWiz phone photos",
} as const;
type Split = keyof typeof splits;
const pct = (n: number) => `${(100 * n).toFixed(1)}%`;

export function Results() {
  const [split, setSplit] = useState<Split>("overall");
  const score = (k: (typeof methods)[number][0]) =>
    split === "vizwiz" ? results[k].vizwiz.overall : results[k].test[split];
  return (
    <section className="mt-12" aria-labelledby="vqa-results">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 id="vqa-results" className="font-serif text-2xl">how often did each model get it right?</h2>
          <p className="mt-1 flex items-center gap-2 text-sm text-mute">
            average agreement with human answers
            <Tip label="how accuracy is scored">
              each question has ten human answers. matching four or more earns full credit. one, two or three matches earn partial credit.
            </Tip>
          </p>
        </div>
        <label className="flex items-center gap-2 text-sm text-mute">
          test questions
          <select className="rounded-md border border-line bg-card px-2 py-1.5 text-ink"
            value={split} onChange={(e) => setSplit(e.target.value as Split)}>
            {Object.entries(splits).map(([k, label]) => <option key={k} value={k}>{label}</option>)}
          </select>
        </label>
      </div>
      <div className="mt-4 space-y-3 rounded-md border border-line bg-card p-4">
        {methods.map(([k, label]) => {
          const { acc } = score(k);
          return <div key={k}>
            <div className="mb-1 flex justify-between gap-3 text-sm">
              <span>{label}</span><span className="font-mono text-xs">{pct(acc)}</span>
            </div>
            <div aria-hidden="true" className="h-2 overflow-hidden rounded-full bg-line/55">
              <div className={`h-full rounded-full ${k === "clip" ? "bg-acc" : "bg-mute/60"}`}
                style={{ width: pct(acc) }} />
            </div>
          </div>;
        })}
      </div>
      <p className="my-3 text-sm leading-relaxed text-mute">
        {split === "overall" ? "adding the picture helped our head beat the question prior. BLIP led on this sample."
          : split === "vizwiz" ? "answers dropped on phone photos, where many questions ask about text or a hard-to-see detail."
          : split === "number" ? "the question prior scored slightly higher than our head on number questions."
          : split === "yes/no" ? "the question alone often gives away the kind of answer expected."
          : "our head gained the most over the question prior on questions outside yes/no and counting."}
        {" "}<Tip label="how many questions were scored">
          this selection has {score("clip").n} questions from {split === "vizwiz" ? "the first VizWiz validation shard" : "VQAv2 validation"}.
        </Tip>
      </p>
      <div className="border-t border-line">
        <More title="full scores and wording changes">
          <p>the last column measures how often a model kept the same answer when a person rephrased the question.</p>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[37rem] border-collapse text-left text-xs">
              <thead><tr className="border-b border-line">
                {["method", "VQAv2", "yes/no", "number", "other", "VizWiz", "same answer"].map((h) =>
                  <th scope="col" key={h} className="px-2 py-1.5 font-medium">{h}</th>)}
              </tr></thead>
              <tbody>
                {methods.map(([k, label]) => {
                  const m = results[k];
                  return <tr className="border-b border-line" key={k}>
                    <th scope="row" className="px-2 py-1.5 font-normal text-ink">{label}</th>
                    {[m.test.overall.acc, m.test["yes/no"].acc, m.test.number.acc, m.test.other.acc,
                      m.vizwiz.overall.acc, m.rephrased.pair_agreement].map((v, i) =>
                      <td className="px-2 py-1.5 font-mono" key={i}>{pct(v)}</td>)}
                  </tr>;
                })}
              </tbody>
            </table>
          </div>
          <p>the browser’s quantized CLIP and ONNX head scored {pct(results.quantized.test.overall.acc)} on the same VQAv2 questions.</p>
        </More>
      </div>
    </section>
  );
}
