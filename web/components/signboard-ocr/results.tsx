"use client";

import { useState } from "react";
import { More, Tip } from "@/components/ui/tip";
import data from "@/lib/signboard-ocr/results.json";
import type { Lang } from "@/lib/signboard-ocr/types";

const methods = [["tesseract", "Tesseract"], ["sparse", "Tesseract sparse"], ["paddle", "PaddleOCR"]] as const;
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;

export function Results() {
  const [lang, setLang] = useState<Lang>("en");
  const res = data.ocr[lang];
  const mt = data.mt[lang];

  return (
    <section className="mt-14 max-w-3xl">
      <h2 className="font-serif text-3xl tracking-tight">how well does it read signs?</h2>
      <p className="mt-2 text-sm text-mute">
        share of annotated words found and read correctly <Tip label="about end-to-end word accuracy">a word counts only if the reader finds a box in the right place and gets the whole word right. higher is better.</Tip>
      </p>
      <div className="my-4 inline-flex overflow-hidden rounded-md border border-line text-sm" aria-label="test set">
        {([["en", "english"], ["hi", "hindi"]] as const).map(([id, name]) => (
          <button key={id} aria-pressed={id === lang} className={`px-4 py-2 ${id === lang ? "bg-ink text-bg" : "bg-card hover:text-acc"}`} onClick={() => setLang(id)}>{name}</button>
        ))}
      </div>
      <ul className="space-y-3">
        {methods.map(([id, label]) => (
          <li key={id} className="grid grid-cols-[8rem_1fr_3.5rem] items-center gap-3 text-sm">
            <span>{label}</span>
            <span className="h-3 overflow-hidden rounded-sm bg-line/50" aria-hidden="true">
              <span className={`block h-full rounded-sm ${id === "paddle" ? "bg-acc" : "bg-mute"}`} style={{ width: pct(res[id].e2e) }} />
            </span>
            <span className="text-right font-mono">{pct(res[id].e2e)}</span>
          </li>
        ))}
      </ul>
      <p className="my-4 text-sm">
        PaddleOCR reads more words correctly on {res.paddle.images} {lang === "en" ? "ICDAR 2015 photos" : "IndicSTR12 photos"}. giving the translator a checked transcript also improves its score on this set.
      </p>
      <div className="border-t border-line">
        <More title="full results">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[630px] text-left text-sm">
              <thead><tr className="border-b border-line">
                <th className="py-2 pr-3">reader</th><th>precision</th><th>recall</th><th>h-mean</th>
                <th>crop accuracy</th><th>letter error</th><th>full photo</th><th>time</th>
              </tr></thead>
              <tbody>
                {methods.map(([id, label]) => { const r = res[id]; return (
                  <tr key={id} className="border-b border-line/70">
                    <th scope="row" className="whitespace-nowrap py-2 pr-3 font-medium">{label}</th>
                    {[r.precision, r.recall, r.hmean, r.word_acc, r.cer, r.e2e].map((x, i) => (
                      <td className="font-mono" key={i}>{pct(x)}</td>
                    ))}
                    <td className="font-mono">{r.ms.toFixed(0)} ms</td>
                  </tr>
                ); })}
              </tbody>
            </table>
          </div>
          <p>precision is the share of predicted boxes that match. recall is the share of real boxes found. h-mean combines the two. crop accuracy and letter error use the annotated word crops. time is the median CPU time to read a photo.</p>
          <p>
            translation (chrF) <Tip label="about chrF">chrF checks for short character sequences shared with a reference translation. runs are scored together from 0 to 100, higher is better.</Tip>
          </p>
          <dl className="grid max-w-sm grid-cols-[1fr_auto] gap-x-4 gap-y-1">
            {([["transcript", "checked transcript"], ["paddle", "PaddleOCR text"], ["tesseract", "Tesseract text"], ["sparse", "Tesseract sparse text"]] as const).map(([id, label]) => (
              <div key={id} className="contents"><dt>{label}</dt><dd className="font-mono">{mt[id].chrf.toFixed(1)}</dd></div>
            ))}
          </dl>
          <p>ten selected sign phrases in each direction, with one checked translation per phrase.</p>
        </More>
      </div>
    </section>
  );
}
