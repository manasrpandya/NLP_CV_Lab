"use client";

import { useState } from "react";
import { data, type row } from "@/lib/question-answering/meta";
import { More, Tip } from "@/components/ui/tip";

const rows = data.rows;
const get = (k: string) => rows.find((r) => r.k === k);

// short plain names for the summary bars
const plain: [string, string, string?][] = [
  ["baseline", "word matching", "picks the sentence that shares the most (rare) words with the question and returns it whole. no neural network, and it can't tell when there's no answer."],
  ["distilbert", "older model", "DistilBERT trained on SQuAD 1.1. it was never taught that a question can be unanswerable, so it always answers."],
  ["student-int8", "this page (39 mb)"],
  ["roberta-base", "mid-size model (500 mb)", "RoBERTa-base trained on SQuAD 2.0, about 3x the size of the model on this page."],
  ["roberta-large", "big model (1.4 gb)", "RoBERTa-large trained on SQuAD 2.0. the model on this page learned from it."],
];

type view = "squad" | "ood" | "doc";
const views: [view, string][] = [
  ["squad", "wikipedia questions"],
  ["ood", "other kinds of text"],
  ["doc", "long documents"],
];
const sub: Record<view, string> = {
  squad: "score on about 6,100 held-out questions from the SQuAD 2.0 validation set, about half of which have no answer in the text. 100 would be a perfect match with the human answers.",
  ood: "the same models, never trained on these, answering questions about news stories, google searches and trivia pages. average over three datasets (1,500 questions each), always forced to give an answer. the bar for this page is the model before 8-bit compression.",
  doc: "600 questions asked about a whole wikipedia article instead of the one paragraph that holds the answer. measured with the model on this page before 8-bit compression.",
};

function Bars({ items, lo = 0, hi = 100, hl }: { items: { k: string; name: string; note?: string; s: number }[]; lo?: number; hi?: number; hl: string }) {
  return (
    <ul className="space-y-2">
      {items.map((d) => (
        <li key={d.k} className="grid grid-cols-[9.5rem_1fr] items-center gap-3 text-sm sm:grid-cols-[13rem_1fr]">
          <span className={`flex items-center gap-1.5 ${d.k === hl ? "font-medium text-acc" : ""}`}>
            {d.name}
            {d.note && <Tip label={`about ${d.name}`}>{d.note}</Tip>}
          </span>
          <span className="flex items-center gap-2">
            <span
              className={`h-4 rounded-sm transition-all duration-500 ${d.k === hl ? "bg-acc" : "bg-mute/50"}`}
              style={{ width: `${Math.max(2, ((d.s - lo) / (hi - lo)) * 100)}%` }}
            />
            <span className="font-mono text-xs">{d.s.toFixed(1)}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}

const f = (v: number, d = 1) => v.toFixed(d);

function Full() {
  return (
    <div>
      <p className="max-w-2xl">
        SQuAD 2.0 validation, split by article: the no-answer threshold of every model was tuned on one half and the numbers
        below are on the other half (6,133 questions). ci = 95% bootstrap interval of F1. ood = F1 on three out-of-domain
        sets with the model forced to answer (not rerun for int8, that row repeats the PyTorch value). ece = calibration error of the confidence before / after a small logistic fit.
        latency is the median per question on 4 cpu threads.
      </p>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-[760px] text-sm">
          <thead>
            <tr className="border-b border-line text-left text-xs text-mute">
              <th className="py-1.5 pr-2 font-normal">model</th>
              <th className="py-1.5 pr-2 text-right font-normal">EM</th>
              <th className="py-1.5 pr-2 text-right font-normal">F1</th>
              <th className="py-1.5 pr-2 text-right font-normal">ci</th>
              <th className="py-1.5 pr-2 text-right font-normal">HasAns F1</th>
              <th className="py-1.5 pr-2 text-right font-normal">NoAns acc</th>
              <th className="py-1.5 pr-2 text-right font-normal">ood F1</th>
              <th className="py-1.5 pr-2 text-right font-normal">ece</th>
              <th className="py-1.5 pr-2 text-right font-normal">mb</th>
              <th className="py-1.5 text-right font-normal">ms</th>
            </tr>
          </thead>
          <tbody className="font-mono">
            {rows.map((r: row) => (
              <tr key={r.k} className={`border-b border-line/60 ${r.k === "student-int8" ? "text-acc" : ""}`}>
                <td className="py-1.5 pr-2 font-sans">{r.label}</td>
                <td className="py-1.5 pr-2 text-right">{f(r.em)}</td>
                <td className="py-1.5 pr-2 text-right">{f(r.f1)}</td>
                <td className="py-1.5 pr-2 text-right text-xs text-mute">
                  {r.f1_ci.length ? `${f(r.f1_ci[0])}-${f(r.f1_ci[1])}` : ""}
                </td>
                <td className="py-1.5 pr-2 text-right">{f(r.has_f1)}</td>
                <td className="py-1.5 pr-2 text-right">{f(r.no_acc)}</td>
                <td className="py-1.5 pr-2 text-right">{f(r.ood_f1)}</td>
                <td className="py-1.5 pr-2 text-right">{r.ece_raw ? `${f(r.ece_raw, 3)} / ${f(r.ece_cal, 3)}` : ""}</td>
                <td className="py-1.5 pr-2 text-right">{r.mb ? r.mb.toFixed(0) : ""}</td>
                <td className="py-1.5 text-right">{r.ms ? r.ms.toFixed(0) : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function Results() {
  const [v, setV] = useState<view>("squad");
  if (!rows.length) return null;
  const st = get("student")!;
  const q8 = get("student-int8") ?? st;
  const dr = data.doc.rows.find((r) => r.k === data.doc.reader);
  const lg = get("roberta-large")!;
  const items =
    v === "squad"
      ? plain.map(([k, name, note]) => ({ k, name, note, s: get(k)?.main_f1 ?? NaN }))
      : v === "ood"
        ? plain.map(([k, name, note]) => ({ k, name, note, s: get(k)?.ood_f1 ?? NaN }))
        : data.doc.rows
            .filter((r) => r.k === data.doc.reader)
            .flatMap((r) => [
              { k: "oracle", name: "given the right paragraph", note: "the easy setting: the model is handed the one paragraph that holds the answer. an upper bound for the others.", s: r.oracle },
              { k: "student", name: "search, then read (this page)", note: `word matching and a small meaning-based search model are combined to pick ${data.doc.k} chunks of about 100 words, and only those are read.`, s: r[data.doc.method as "hybrid"] },
              { k: "bm25", name: "word matching search only", s: r.bm25 },
              { k: "dense", name: "meaning search only", note: "a small sentence-embedding model (all-MiniLM-L6-v2) compares the question with each chunk.", s: r.dense },
              ...(r.all !== null ? [{ k: "all", name: "read every chunk (slow)", note: "no search at all: every chunk of the article is read and the strongest answer wins. it takes the longest.", s: r.all }] : []),
            ]);
  const ok = items.filter((i) => !Number.isNaN(i.s));
  const take: Record<view, string> = {
    squad: `the model on this page scores ${f(q8.main_f1)}, about ${f(lg.main_f1 - q8.main_f1, 0)} points below the big model it learned from, at about 1/34 of the file size. just matching words scores ${f(get("baseline")?.main_f1 ?? 0)}.`,
    ood: `every model loses a lot on text it wasn't trained on (about ${f(st.has_f1 - st.ood_f1, 0)} points for this one), and the ranking stays the same. bigger models hold up a little better.`,
    doc: `searching first beats reading everything (${f(dr?.hybrid ?? 0)} against ${f(dr?.all ?? 0)}): with about 90 chunks per article there are many more chances to pick a convincing wrong answer. combining the two searches did a little better than either alone.`,
  };
  return (
    <section className="mt-16">
      <h2 className="flex items-center gap-2 font-serif text-3xl tracking-tight">
        how well does it work?
        <Tip label="what is the score">
          the score is F1: how much the model&apos;s answer overlaps with the answer a person wrote, from 0 to 100. when there
          is no answer, saying so counts as 100 and giving one as 0.
        </Tip>
      </h2>
      <div className="mt-4 inline-flex overflow-hidden rounded-md border border-line text-sm">
        {views.map(([k, l]) => (
          <button key={k} onClick={() => setV(k)} className={`px-3 py-1.5 ${v === k ? "bg-ink text-bg" : "bg-card"}`}>
            {l}
          </button>
        ))}
      </div>
      <p className="mt-3 max-w-2xl text-sm text-mute">{sub[v]}</p>
      <div className="mt-5 max-w-2xl">
        <Bars items={ok} hl={v === "doc" ? "student" : "student-int8"} />
      </div>
      <p className="mt-4 max-w-2xl text-sm">{take[v]}</p>
      <div className="mt-6 max-w-5xl border-t border-line">
        <More title="full results table">
          <Full />
        </More>
      </div>
    </section>
  );
}
