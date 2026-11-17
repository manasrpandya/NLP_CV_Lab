"use client";

import { useEffect, useRef, useState } from "react";
import samples from "@/lib/question-answering/samples.json";
import { More, Tip } from "@/components/ui/tip";
import { useModel, type ans, type mstate } from "./use-model";

type sample = { id: string; name: string; title: string; rev: number; long: boolean; qs: string[]; text: string; words: number };
const ss = samples as sample[];

type mode = "one" | "doc";
const modes: { k: mode; name: string; sub: string }[] = [
  { k: "one", name: "one passage", sub: "read the whole text at once" },
  { k: "doc", name: "whole document", sub: "find the right parts, then read them" },
];
const about: Record<mode, string> = {
  one: "reads the text from start to finish, in overlapping pieces, and picks the best answer anywhere in it. fine for a few paragraphs.",
  doc: "cuts the text into short overlapping chunks, finds the few that look most related to your question, reads only those and picks the best answer. faster and more accurate on long texts.",
};

const maxChars = 100_000;
const words = (s: string) => (s.match(/\S+/g) ?? []).length;

function Step({ n, children }: { n: number; children: React.ReactNode }) {
  return (
    <p className="mb-2 flex items-center gap-2 text-sm">
      <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-ink font-mono text-[11px] text-bg">
        {n}
      </span>
      {children}
    </p>
  );
}

const mb = (n: number) => `${(n / 2 ** 20).toFixed(0)} mb`;

// text with some character ranges shaded. ranges must not overlap
type hl = { a: number; b: number; k: "main" | "alt" };
function Marked({ text, hs }: { text: string; hs: hl[] }) {
  const xs = [...hs].sort((p, q) => p.a - q.a);
  const out: React.ReactNode[] = [];
  let at = 0;
  xs.forEach((h, i) => {
    if (h.a < at) return;
    if (h.a > at) out.push(text.slice(at, h.a));
    out.push(
      <mark
        key={i}
        className={h.k === "main" ? "rounded-sm bg-acc/25 px-0.5 font-medium text-ink" : "rounded-sm border-b border-dotted border-mute bg-transparent text-ink"}
      >
        {text.slice(h.a, h.b)}
      </mark>,
    );
    at = h.b;
  });
  out.push(text.slice(at));
  return <>{out}</>;
}

// the paragraph around a span, trimmed to about 240 characters either side
function around(text: string, a: number, b: number, pad = 240) {
  let s = Math.max(0, a - pad);
  let e = Math.min(text.length, b + pad);
  const ps = text.lastIndexOf("\n\n", a);
  if (ps !== -1 && ps + 2 >= s) s = ps + 2;
  const pe = text.indexOf("\n\n", b);
  if (pe !== -1 && pe <= e) e = pe;
  if (s > 0 && text[s - 1] !== "\n") {
    const w = text.indexOf(" ", s);
    if (w !== -1 && w < a) s = w + 1;
  }
  if (e < text.length && text[e] !== "\n") {
    const w = text.lastIndexOf(" ", e);
    if (w > b) e = w;
  }
  return { s, e };
}

function Busy({ st, mode, txt }: { st: mstate; mode: mode; txt: string }) {
  let msg = "reading...";
  let f = 0;
  if (mode === "doc" && st.search.total && st.search.loaded < st.search.total) {
    f = st.search.loaded / st.search.total;
    msg = `downloading the search model ${Math.round(f * 100)}% (${mb(st.search.total)}, only the first time)`;
  } else if (mode === "doc" && st.index.total && st.index.loaded < st.index.total) {
    f = st.index.loaded / st.index.total;
    msg = `indexing the document ${Math.round(f * 100)}%`;
  }
  return (
    <div className="flex min-h-40 flex-col items-center justify-center gap-3 p-6 text-sm text-mute">
      <div className="h-1.5 w-full max-w-xs overflow-hidden rounded-full bg-line">
        <div className={`h-full bg-acc transition-[width] ${f ? "" : "animate-pulse"}`} style={{ width: f ? `${Math.max(3, f * 100)}%` : "35%" }} />
      </div>
      <p className="text-center">{msg}</p>
      <p className="max-w-md text-center text-xs">{txt}</p>
    </div>
  );
}

function Loading({ st }: { st: mstate }) {
  if (st.phase === "error")
    return <p className="p-6 text-sm text-acc">the model could not be loaded: {st.msg}. try reloading the page.</p>;
  const f = st.reader.total ? st.reader.loaded / st.reader.total : 0;
  return (
    <div className="flex min-h-48 flex-col items-center justify-center gap-3 p-6 text-sm text-mute">
      <div className="h-1.5 w-full max-w-xs overflow-hidden rounded-full bg-line">
        <div className="h-full bg-acc transition-[width]" style={{ width: `${Math.max(3, f * 100)}%` }} />
      </div>
      <p className="text-center">
        {st.reader.total
          ? `downloading the model ${Math.round(f * 100)}% (${mb(st.reader.total)}, only the first time)`
          : "starting the model (only slow the first time)"}
      </p>
    </div>
  );
}

function Answer({ r, text, mode, q }: { r: ans; text: string; mode: mode; q: string }) {
  const all = r.answer ? [r.answer, ...r.alts] : [];
  const [sel, setSel] = useState(0);
  const cur = r.found ? all[sel] : undefined;
  const pct = Math.round(r.conf * 100);
  const hs: hl[] = r.found ? all.map((x, i) => ({ a: x.a, b: x.b, k: i === sel ? "main" : "alt" })) : [];
  const w = cur ? around(text, cur.a, cur.b) : null;
  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-line bg-card p-4">
        {r.found && cur ? (
          <>
            <p className="text-sm text-mute">the answer is</p>
            <p className="mt-1 font-serif text-3xl leading-tight break-words">{cur.t}</p>
            <p className="mt-2 flex items-center gap-1.5 text-sm">
              <span className="rounded-sm border border-line px-1.5 py-0.5 font-mono text-xs">{sel === 0 ? r.word : "other option"}</span>
              <Tip label="what does this mean">
                the model is {pct}% confident that the text contains an answer and that this is the right piece of it. it has
                been checked on held-out questions: when it says about 80%, it is right about 80% of the time.
              </Tip>
            </p>
          </>
        ) : (
          <>
            <p className="text-sm text-mute">the answer is</p>
            <p className="mt-1 font-serif text-3xl leading-tight">not in the text</p>
            <p className="mt-2 flex items-center gap-1.5 text-sm text-mute">
              nothing here answers &ldquo;{q.trim()}&rdquo;, so it says so instead of guessing.
              <Tip label="how does it know">
                this model was trained on questions that can&apos;t be answered from their text. when its best answer
                scores no better than its &ldquo;there is no answer&rdquo; score by a set margin, it abstains. it is{" "}
                {Math.round((1 - r.pa) * 100)}% sure the answer is missing ({r.word}).
              </Tip>
            </p>
            {r.answer && (
              <details className="mt-3 text-sm text-mute">
                <summary className="cursor-pointer hover:text-ink">show its best guess anyway</summary>
                <p className="mt-2">
                  <span className="font-medium text-ink">{r.answer.t}</span>, but it does not trust it.
                </p>
              </details>
            )}
          </>
        )}
      </div>

      {r.found && w && (
        <div className="rounded-lg border border-line bg-card p-4">
          <h3 className="mb-2 font-serif text-xl">where it found it</h3>
          <p className="text-sm leading-relaxed whitespace-pre-line">
            {w.s > 0 && <span className="text-mute">… </span>}
            <Marked text={text.slice(w.s, w.e)} hs={hs.map((h) => ({ ...h, a: h.a - w.s, b: h.b - w.s })).filter((h) => h.a >= 0 && h.b <= w.e - w.s)} />
            {w.e < text.length && <span className="text-mute"> …</span>}
          </p>
          {all.length > 1 && (
            <div className="mt-4">
              <p className="mb-1.5 flex items-center gap-1.5 text-xs text-mute">
                other possibilities
                <Tip label="what are these">
                  the next best pieces of text it considered, in order. tap one to see it in context. when the main answer is
                  wrong, the right one is often here.
                </Tip>
              </p>
              <div className="flex flex-wrap gap-2">
                {all.map((x, i) => (
                  <button
                    key={i}
                    onClick={() => setSel(i)}
                    className={`rounded-full border px-3 py-1 text-xs ${i === sel ? "border-acc text-ink" : "border-line text-mute hover:text-ink"}`}
                  >
                    {x.t.length > 40 ? `${x.t.slice(0, 40)}…` : x.t}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {mode === "doc" && r.chunks && (
        <div className="rounded-lg border border-line bg-card p-4">
          <h3 className="mb-1 flex items-center gap-2 font-serif text-xl">
            what it read
            <Tip label="how the chunks are chosen">
              the text was cut into {r.nchunks} overlapping chunks of about 100 words. a quick search (word matching plus a
              small meaning-based model) picked the {r.chunks.length} that look most related to the question, and only those
              were read in full. each chunk gets its own answer, and the one with the strongest score wins.
            </Tip>
          </h3>
          <p className="mb-2 text-xs text-mute">
            {r.chunks.length} of {r.nchunks} chunks. tap one to see it.
          </p>
          <div className="border-t border-line">
            {r.chunks.map((c) => (
              <More key={c.rank} title={`${c.rank}. ${text.slice(c.a, c.a + 70).replace(/\s+/g, " ")}…${c.used ? "  (used)" : ""}`}>
                <p className="whitespace-pre-line">
                  <Marked
                    text={text.slice(c.a, c.b)}
                    hs={r.answer && c.used && r.answer.a >= c.a && r.answer.b <= c.b ? [{ a: r.answer.a - c.a, b: r.answer.b - c.a, k: "main" }] : []}
                  />
                </p>
                <p className="mt-1 font-mono text-xs">
                  best answer in this chunk: {c.ans || "none"} (score {c.d.toFixed(1)})
                </p>
              </More>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function Demo() {
  const { st, ask } = useModel();
  const [si, setSi] = useState(0);
  const [text, setText] = useState(ss[0].text);
  const [q, setQ] = useState(ss[0].qs[0]);
  const [mode, setMode] = useState<mode>("one");
  const [out, setOut] = useState<{ key: string; a?: ans; err?: string } | null>(null);
  const manual = useRef(false);
  const ready = st.phase === "ready";
  const nw = words(text);
  const rec: mode = nw > 700 ? "doc" : "one";

  // a result only counts while it belongs to the current text, question and mode, so a stale one is never shown
  const key = `${mode}|${q.trim()}|${text}`;
  const can = ready && !!text.trim() && !!q.trim();
  const cur = out && out.key === key ? out : null;
  const busy = can && !cur;
  const r = cur?.a ?? null;
  const err = cur?.err ?? "";

  useEffect(() => {
    if (!can) return;
    let live = true;
    const t = setTimeout(async () => {
      try {
        const a = await ask(q.trim(), text.trim().slice(0, maxChars), mode);
        if (live) setOut({ key, a });
      } catch (e) {
        if (live) setOut({ key, err: String(e instanceof Error ? e.message : e) });
      }
    }, 450);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [can, key, q, text, mode, ask]);

  const pick = (i: number) => {
    setSi(i);
    setText(ss[i].text);
    setQ(ss[i].qs[0]);
    setMode(ss[i].long ? "doc" : "one");
    manual.current = false;
  };

  return (
    <section>
      <Step n={1}>pick a text and ask it something</Step>
      <div className="flex flex-wrap gap-2">
        {ss.map((s, i) => (
          <button
            key={s.id}
            onClick={() => pick(i)}
            className={`rounded-full border px-3 py-1 text-xs hover:text-ink ${text === s.text ? "border-acc text-ink" : "border-line text-mute"}`}
          >
            {s.name}
          </button>
        ))}
        <label className="cursor-pointer rounded-full border border-dashed border-line px-3 py-1 text-xs text-mute hover:text-ink">
          upload a .txt
          <input
            type="file"
            accept=".txt,text/plain"
            className="hidden"
            onChange={async (e) => {
              const f = e.target.files?.[0];
              if (!f) return;
              const t = (await f.text()).slice(0, maxChars);
              setText(t);
              setQ("");
              if (!manual.current) setMode(words(t) > 700 ? "doc" : "one");
              e.target.value = "";
            }}
          />
        </label>
      </div>
      <textarea
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          if (!manual.current) setMode(words(e.target.value) > 700 ? "doc" : "one");
        }}
        rows={7}
        maxLength={maxChars}
        placeholder="paste any text here: an article, an email, notes..."
        className="mt-2 w-full resize-y rounded-lg border border-line bg-card p-3 text-sm leading-relaxed outline-none focus:border-mute"
      />
      <p className="mt-1 text-xs text-mute">
        {nw} words{text.length >= maxChars ? " (cut at 100,000 characters)" : ""}
        {ss.find((s) => s.text === text) && (
          <>
            {" "}
            · from{" "}
            <a className="underline" href={`https://en.wikipedia.org/w/index.php?title=${ss.find((s) => s.text === text)!.title.replace(/ /g, "_")}&oldid=${ss.find((s) => s.text === text)!.rev}`}>
              wikipedia: {ss.find((s) => s.text === text)!.title}
            </a>
            , cc by-sa 4.0, shortened
          </>
        )}
      </p>

      <input
        value={q}
        onChange={(e) => setQ(e.target.value)}
        placeholder="ask a question about the text, e.g. who, when, where, how many..."
        className="mt-4 w-full rounded-lg border border-line bg-card p-3 text-base outline-none focus:border-mute"
      />
      {ss[si] && text === ss[si].text && (
        <div className="mt-2 flex flex-wrap gap-2">
          {ss[si].qs.map((x) => (
            <button
              key={x}
              onClick={() => setQ(x)}
              className={`rounded-full border px-3 py-1 text-xs hover:text-ink ${q === x ? "border-acc text-ink" : "border-line text-mute"}`}
            >
              {x}
            </button>
          ))}
        </div>
      )}

      <div className="mt-6">
        <Step n={2}>
          pick how to read it
          <Tip label="what is the difference">
            &ldquo;one passage&rdquo; feeds the model the whole text. that is simple and exact, but slow on a long text.
            &ldquo;whole document&rdquo; first picks the few chunks most likely to hold the answer, then reads only those.
          </Tip>
        </Step>
        <div className="grid grid-cols-2 gap-2">
          {modes.map((m) => (
            <button
              key={m.k}
              onClick={() => {
                manual.current = true;
                setMode(m.k);
              }}
              aria-pressed={mode === m.k}
              className={`relative rounded-lg border-2 p-2.5 text-left transition-colors sm:p-3 ${mode === m.k ? "border-acc bg-acc/10" : "border-line bg-card hover:border-mute"}`}
            >
              <span className="block text-sm font-medium sm:text-base">{m.name}</span>
              <span className="mt-0.5 block text-[11px] leading-snug text-mute sm:text-xs">{m.sub}</span>
              {m.k === rec && (
                <span className="absolute top-2 right-2 hidden rounded-sm bg-acc px-1 font-mono text-[10px] text-bg sm:inline">best</span>
              )}
            </button>
          ))}
        </div>
        <p className="mt-2 text-sm text-mute">{about[mode]}</p>
      </div>

      <div className="mt-5 flex h-4 items-center justify-end gap-1.5 font-mono text-xs text-mute">
        {ready && (
          <>
            {busy ? "reading..." : r ? `${r.ms.toFixed(0)} ms` : ""} {(busy || r) && "·"}{" "}
            {st.backend.startsWith("webgpu") ? "on your gpu" : "on your cpu"}
            <Tip label="where it runs">
              the model ({st.backend}) runs inside this browser tab and nothing you type is sent anywhere. with webgpu it
              uses your graphics card, otherwise a compact 8-bit version (41 mb) runs on the cpu with webassembly.
            </Tip>
          </>
        )}
      </div>

      <div className="mt-2">
        {!ready ? (
          <div className="rounded-lg border border-line bg-card">
            <Loading st={st} />
          </div>
        ) : err ? (
          <p className="rounded-lg border border-line bg-card p-4 text-sm text-acc">something went wrong: {err}</p>
        ) : busy ? (
          <div className="rounded-lg border border-line bg-card">
            <Busy st={st} mode={mode} txt={`question: ${q.trim()}`} />
          </div>
        ) : r ? (
          <Answer key={`${q}|${mode}|${text.length}`} r={r} text={text.slice(0, maxChars)} mode={mode} q={q} />
        ) : (
          <p className="rounded-lg border border-dashed border-line p-6 text-center text-sm text-mute">
            {text.trim() ? "type a question above and the answer shows up here." : "add some text first."}
          </p>
        )}
      </div>
    </section>
  );
}
