"use client";

import { useState } from "react";
import { More, Tip } from "@/components/ui/tip";
import runs from "@/lib/image-captioning/results.json";

type Run = {
  kind: string; mode: string; dataset: string; images: number;
  cider: number; bleu1: number; bleu2: number; bleu3: number; bleu4: number;
  meteor: number; rouge: number; clip: number | null;
  vocab: number; distinct1: number; distinct2: number; single_ms_median: number;
};

const names: Record<string, string> = {
  cnn: "CNN + LSTM", vit: "ViT + GPT-2", blip: "BLIP-base",
  git: "GIT-base", vitgpt2: "ViT-GPT2-COCO",
};

export function Results() {
  const [subset, setSubset] = useState("flickr8k");
  const data = runs as Run[];
  const splits = ["flickr8k", "flickr30k"].filter((name) => data.some((r) => r.dataset.startsWith(name)));
  const rows = data.filter((r) => r.dataset.startsWith(subset));
  const main = rows.filter((r) => r.mode === "greedy");
  if (!main.length) return null;
  const best = Math.max(...main.map((r) => r.cider), 0.01);
  return (
    <section className="mt-12 max-w-3xl">
      <h2 className="mb-2 font-serif text-2xl">how the models compared</h2>
      <p className="mb-4 text-sm text-mute">
        higher bars mean the captions used more of the same wording as people describing the same photos.{" "}
        <Tip label="what CIDEr measures">
          CIDEr compares phrases with five human captions per photo. Phrases that are common across many photos
          count less.
        </Tip>
      </p>
      {splits.length > 1 && (
        <div className="mb-4 flex flex-wrap gap-2">
          {splits.map((name) => (
            <button key={name} type="button" onClick={() => setSubset(name)} aria-pressed={name === subset}
                    className={`rounded-md border px-3 py-1.5 text-sm ${name === subset ? "border-acc bg-acc/10" : "border-line"}`}>
              {name === "flickr8k" ? "Flickr8k" : "Flickr30k"}
            </button>
          ))}
        </div>
      )}
      {subset === "flickr30k" && (
        <p className="mb-3 text-sm text-mute">this test excludes photos that also appear in Flickr8k.</p>
      )}
      <div className="space-y-2">
        {main.map((r) => (
          <div key={r.kind} className="grid grid-cols-[minmax(7.5rem,auto)_1fr_3rem] items-center gap-2 text-sm">
            <span>{names[r.kind]}</span>
            <div className="h-2.5 rounded-sm bg-card" aria-hidden>
              <div className="h-full rounded-sm bg-acc" style={{ width: `${100 * r.cider / best}%` }} />
            </div>
            <span className="text-right font-mono">{r.cider.toFixed(2)}</span>
          </div>
        ))}
      </div>
      <div className="mt-5 border-t border-line">
        <More title="scores for each writing method">
          <p>
            the table uses each run’s test images and the same five human captions per photo.{" "}
            <Tip label="how to read the scores">
              BLEU, METEOR and ROUGE-L also compare text with human captions. CLIPScore compares the caption
              directly with the photo. Dist-1 and Dist-2 measure the proportion of unique words and word pairs.
              time is the median for one image after warm-up.
            </Tip>
          </p>
          <div className="overflow-x-auto">
            <table className="w-full whitespace-nowrap text-left tabular-nums">
              <thead className="text-ink">
                <tr>
                  {["model", "method", "photos", "CIDEr", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR",
                    "ROUGE-L", "CLIPScore", "words", "dist-1", "dist-2", "ms/photo"]
                    .map((h) => <th className="p-2 font-medium" key={h} scope="col">{h}</th>)}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr className="border-t border-line" key={`${r.kind}-${r.mode}`}>
                    {[names[r.kind], r.mode, r.images, r.cider.toFixed(3),
                      ...[r.bleu1, r.bleu2, r.bleu3, r.bleu4, r.meteor, r.rouge].map((n) => n.toFixed(3)),
                      r.clip?.toFixed(3) ?? "n/a", r.vocab, r.distinct1.toFixed(3), r.distinct2.toFixed(3),
                      r.single_ms_median.toFixed(1)]
                      .map((v, i) => <td className="p-2" key={i}>{v}</td>)}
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
