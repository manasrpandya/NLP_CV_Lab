"use client";

import { useState } from "react";

import { More, Tip } from "@/components/ui/tip";
import model from "@/lib/facial-landmarks/model.json";

const sets = {
  all: "all faces", pose: "large pose", expression: "expression", illumination: "lighting",
  makeup: "makeup", occlusion: "occlusion", blur: "blur",
} as const;
type Subset = keyof typeof sets;
type Scores = { n: number; nme: number; failure: number; auc: number };
type Eyes = { recall: number; matched_iou: number };
const methods = [["mean_shape", "mean face"], ["ours", "landmark model"], ["pipnet", "PIPNet reference"]] as const;
const fmt = (n: number) => `${(100 * n).toFixed(1)}%`;

export function Results() {
  const [subset, setSubset] = useState<Subset>("all");
  const { landmarks, eyes, cewBalanced } = model as typeof model & {
    landmarks: Record<(typeof methods)[number][0], Record<Subset, Scores>>;
    eyes: Record<Subset, { haar: Eyes; ours: Eyes }>;
    cewBalanced: number;
  };
  const scale = Math.max(...methods.map(([k]) => landmarks[k][subset].nme));
  return (
    <section className="mt-12" aria-labelledby="face-test-scores">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 id="face-test-scores" className="font-serif text-2xl">how close were the marks?</h2>
          <p className="mt-1 flex items-center gap-2 text-sm text-mute">
            average point error, shorter is better
            <Tip label="about average point error">normalised mean error (NME) measures the average distance from a predicted point to its label, divided by the distance between the outer eye corners.</Tip>
          </p>
        </div>
        <label className="flex items-center gap-2 text-sm text-mute">
          test faces
          <select className="rounded-md border border-line bg-card px-2 py-1.5 text-ink" value={subset}
            onChange={(e) => setSubset(e.target.value as Subset)}>
            {Object.entries(sets).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
      </div>
      <div className="mt-4 space-y-3 rounded-md border border-line bg-card p-4">
        {methods.map(([k, lbl]) => {
          const val = landmarks[k][subset].nme;
          return <div key={k}>
            <div className="mb-1 flex items-baseline justify-between gap-3 text-sm">
              <span>{lbl}</span><span className="font-mono text-xs">{fmt(val)}</span>
            </div>
            <div aria-hidden="true" className="h-2 overflow-hidden rounded-full bg-line/55">
              <div className={`h-full rounded-full ${k === "ours" ? "bg-acc" : "bg-mute/55"}`} style={{ width: `${100 * val / scale}%` }} />
            </div>
          </div>;
        })}
      </div>
      <p className="my-3 flex flex-wrap items-center gap-x-2 text-sm leading-relaxed text-mute">
        {subset === "all" ? "the landmark model places the points much closer than a fixed average face." :
          `the chart shows only ${sets[subset]} faces. the same face may belong to more than one group.`}
        <Tip label="about the comparison">these WFLW results start from annotation boxes. the pretrained PIPNet reference used the same face crops and was evaluated outside the browser.</Tip>
      </p>
      <div className="grid gap-2 sm:grid-cols-2">
        <p className="rounded-md border border-line px-3 py-2 text-sm leading-relaxed">
          eye boxes matched <span className="font-mono">{fmt(eyes[subset].haar.recall)}</span> of labelled eyes with the classic detector
          and <span className="font-mono">{fmt(eyes[subset].ours.recall)}</span> with the landmark model.{" "}
          <Tip label="about an eye box match">the predicted box must overlap the labelled box by at least 30% of their combined area. each box can match one eye.</Tip>
        </p>
        <p className="rounded-md border border-line px-3 py-2 text-sm leading-relaxed">
          the open or closed rule averaged <span className="font-mono">{fmt(cewBalanced)}</span> across classes on detected CEW test faces.{" "}
          <Tip label="about the eye state test">CEW is a separate photo set in which both eyes have the same label. the test averages the two eye ratios before classifying the face.</Tip>
        </p>
      </div>
      <div className="mt-5 border-t border-line">
        <More title="full scores for this test group">
          <p>
            {landmarks.ours[subset].n.toLocaleString("en")} labelled faces.{" "}
            <Tip label="about failure and AUC">failure is the percentage of faces with error above 10%. AUC is the area under the cumulative error curve up to 10%, normalised so higher is better.</Tip>
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums sm:text-sm">
              <thead><tr className="border-b border-line">
                <th scope="col" className="py-2 pr-2 font-medium">method</th>
                {["NME ↓", "failure ↓", "AUC ↑"].map((k) => <th key={k} scope="col" className="px-1.5 font-medium">{k}</th>)}
              </tr></thead>
              <tbody>
                {methods.map(([k, lbl]) => <tr key={k} className="border-b border-line/60">
                  <th scope="row" className="py-2 pr-2 font-medium">{lbl}</th>
                  {(["nme", "failure", "auc"] as const).map((m) =>
                    <td className="px-1.5 font-mono" key={m}>{fmt(landmarks[k][subset][m])}</td>)}
                </tr>)}
              </tbody>
            </table>
          </div>
        </More>
      </div>
    </section>
  );
}
