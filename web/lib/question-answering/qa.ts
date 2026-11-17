// span-extraction qa, a port of src/qa/reader.py + retrieve.py. same windows, same scoring, so the
// browser gives the numbers the python side measured.
export type span = { t: string; s: number; a: number; b: number };
export type res = { best: span | null; nul: number; nb: span[] };
export type cal = { thr: number; a: number; b: number; c: number; d: number };

export const maxLen = 384;
export const stride = 128;
const maxAns = 30;
const topn = 20;

// minimal view of the tokenizer / model we need, so this file stays testable without the library
export type tk = {
  tokenize: (s: string) => string[];
  convert_tokens_to_ids: (t: string[]) => number[];
};
export type lg = { start: Float32Array; end: Float32Array };
export type fwd = (ids: number[][], pad: number) => Promise<lg[]>;

// byte-level bpe token strings have one char per utf-8 byte, so token.length is its byte length.
// byte positions are mapped back to utf-16 indices of the original text
function byteMaps(s: string) {
  const n = new TextEncoder().encode(s).length;
  const st = new Int32Array(n + 1);
  const en = new Int32Array(n + 1);
  let pos = 0;
  let idx = 0;
  for (const ch of s) {
    const nb = new TextEncoder().encode(ch).length;
    for (let j = 0; j < nb; j++) {
      st[pos + j] = idx;
      en[pos + j + 1] = idx + ch.length;
    }
    pos += nb;
    idx += ch.length;
  }
  st[n] = idx;
  return { st, en };
}

export function prep(tok: tk, q: string, ctx: string) {
  const qt = tok.convert_tokens_to_ids(tok.tokenize(q.trim())).slice(0, 64);
  const ct = tok.tokenize(ctx);
  const ci = tok.convert_tokens_to_ids(ct);
  const m = byteMaps(ctx);
  const a: number[] = [];
  const b: number[] = [];
  let pos = 0;
  for (const t of ct) {
    a.push(m.st[pos]);
    pos += t.length;
    b.push(m.en[pos]);
  }
  const [cls, sep] = tok.convert_tokens_to_ids(["<s>", "</s>"]);
  const room = maxLen - qt.length - 4;
  const step = room - stride;
  const wins: { ids: number[]; cs: number; st: number; n: number }[] = [];
  for (let st = 0; ; st += step) {
    const en = Math.min(st + room, ci.length);
    const ids = [cls, ...qt, sep, sep, ...ci.slice(st, en), sep];
    wins.push({ ids, cs: qt.length + 3, st, n: en - st });
    if (en >= ci.length) break;
  }
  return { wins, a, b };
}

function topIdx(x: Float32Array, lo: number, hi: number, k: number) {
  const ix: number[] = [];
  for (let i = lo; i < hi; i++) ix.push(i);
  ix.sort((p, q) => x[q] - x[p]);
  return ix.slice(0, k);
}

export function decode(p: ReturnType<typeof prep>, lgs: lg[], ctx: string): res {
  const cand = new Map<string, span>();
  let nul = Infinity;
  p.wins.forEach((w, i) => {
    const { start: s, end: e } = lgs[i];
    nul = Math.min(nul, s[0] + e[0]);
    const lo = w.cs;
    const hi = w.cs + w.n;
    const si = topIdx(s, lo, hi, topn);
    const ei = topIdx(e, lo, hi, topn);
    for (const x of si)
      for (const y of ei) {
        if (y < x || y - x + 1 > maxAns) continue;
        let a = p.a[w.st + x - lo];
        const b = p.b[w.st + y - lo];
        while (a < b && /\s/.test(ctx[a])) a++;
        const t = ctx.slice(a, b);
        if (!t.trim()) continue;
        const sc = s[x] + e[y];
        const old = cand.get(t);
        if (!old || sc > old.s) cand.set(t, { t, s: sc, a, b });
      }
  });
  const nb = [...cand.values()].sort((x, y) => y.s - x.s).slice(0, 8);
  return { best: nb[0] ?? null, nul, nb };
}

export async function read(tok: tk, f: fwd, pad: number, q: string, ctx: string, bs = 8): Promise<res> {
  const p = prep(tok, q, ctx);
  const out: lg[] = [];
  for (let i = 0; i < p.wins.length; i += bs) out.push(...(await f(p.wins.slice(i, i + bs).map((w) => w.ids), pad)));
  return decode(p, out, ctx);
}

const sig = (z: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));

export function gap(r: res) {
  return r.nb.length > 1 ? Math.min(r.nb[0].s - r.nb[1].s, 10) : 10;
}

// score of the best span minus the null score. above the threshold means "the answer is in the text"
export const diff = (r: res) => (r.best ? r.best.s - r.nul : -Infinity);

export function verdict(r: res, c: cal) {
  const d = diff(r);
  const pa = sig(c.a * d + c.b);
  const found = d > c.thr;
  const ps = sig(c.c * gap(r) + c.d);
  return { found, pa, conf: found ? pa * ps : 1 - pa, d };
}

// plain words for the number
export function words(p: number, found: boolean) {
  if (found) return p >= 0.85 ? "very sure" : p >= 0.6 ? "fairly sure" : p >= 0.35 ? "not very sure" : "just a guess";
  return p >= 0.85 ? "very sure it is not there" : p >= 0.6 ? "fairly sure it is not there" : "unsure";
}

// alternatives: other spans that do not overlap the chosen one
export function alts(r: res, n = 3) {
  const b = r.best;
  if (!b) return [];
  const out: span[] = [];
  for (const x of r.nb.slice(1)) {
    if (x.a < b.b && b.a < x.b) continue;
    if (out.some((o) => x.a < o.b && o.a < x.b)) continue;
    out.push(x);
    if (out.length >= n) break;
  }
  return out;
}

// ---- long documents: chunk, retrieve, read ----

export type chunk = { a: number; b: number; t: string };

export function chunks(text: string, w = 100, st = 50): chunk[] {
  const ws = [...text.matchAll(/\S+/g)].map((m) => [m.index!, m.index! + m[0].length] as const);
  const out: chunk[] = [];
  if (!ws.length) return out;
  for (let i = 0; ; i += st) {
    const j = Math.min(i + w, ws.length);
    out.push({ a: ws[i][0], b: ws[j - 1][1], t: text.slice(ws[i][0], ws[j - 1][1]) });
    if (j === ws.length) return out;
  }
}

const stop = new Set(
  "a an the of in on at to for from by with and or is are was were be been it its this that as which who whom what when where why how did do does".split(" "),
);
const toks = (s: string) => (s.toLowerCase().match(/\w+/g) ?? []).filter((t) => !stop.has(t));

export class bm25 {
  tf: Map<string, number>[];
  dl: number[];
  avg: number;
  idf = new Map<string, number>();
  constructor(
    docs: string[],
    private k1 = 1.2,
    private b = 0.75,
  ) {
    this.tf = docs.map((d) => {
      const m = new Map<string, number>();
      for (const t of toks(d)) m.set(t, (m.get(t) ?? 0) + 1);
      return m;
    });
    this.dl = this.tf.map((m) => [...m.values()].reduce((x, y) => x + y, 0));
    this.avg = Math.max(this.dl.reduce((x, y) => x + y, 0) / Math.max(docs.length, 1), 1e-9);
    const df = new Map<string, number>();
    for (const m of this.tf) for (const t of m.keys()) df.set(t, (df.get(t) ?? 0) + 1);
    const n = docs.length;
    for (const [t, v] of df) this.idf.set(t, Math.log(1 + (n - v + 0.5) / (v + 0.5)));
  }
  score(q: string) {
    const out = new Array(this.tf.length).fill(0);
    for (const t of new Set(toks(q))) {
      const idf = this.idf.get(t);
      if (idf === undefined) continue;
      this.tf.forEach((m, i) => {
        const f = m.get(t) ?? 0;
        out[i] += (idf * f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + (this.b * this.dl[i]) / this.avg));
      });
    }
    return out;
  }
}

const z = (x: number[]) => {
  const m = x.reduce((a, b) => a + b, 0) / x.length;
  const sd = Math.sqrt(x.reduce((a, b) => a + (b - m) ** 2, 0) / x.length) + 1e-9;
  return x.map((v) => (v - m) / sd);
};

// hybrid = z-scored bm25 + z-scored cosine, the same fusion as doc.py
export function fuse(sb: number[], sd: number[]) {
  const a = z(sb);
  const b = z(sd);
  return a.map((v, i) => v + b[i]);
}

export function rank(sc: number[], k: number) {
  return sc
    .map((v, i) => [v, i] as const)
    .sort((x, y) => y[0] - x[0] || x[1] - y[1])
    .slice(0, k)
    .map((x) => x[1]);
}
