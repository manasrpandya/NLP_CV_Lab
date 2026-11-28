import type { Point, Quad, Word } from "./types";

export const rect = (l: number, t: number, r: number, b: number): Quad => [[l, t], [r, t], [r, b], [l, b]];
export const length = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const center = (word: Word, axis: 0 | 1) => word.quad.reduce((sum, p) => sum + p[axis], 0) / 4;

export function components(prob: Float32Array, w: number, h: number, width: number, height: number): Quad[] {
  const seen = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  const out: Quad[] = [];
  for (let idx = 0; idx < prob.length; idx++) {
    if (seen[idx] || prob[idx] <= 0.3) continue;
    seen[idx] = 1;
    queue[0] = idx;
    let n = 1, sx = 0, sy = 0, xx = 0, yy = 0, xy = 0, score = 0;
    for (let at = 0; at < n; at++) {
      const p = queue[at], x = p % w, y = Math.floor(p / w);
      sx += x; sy += y; xx += x * x; yy += y * y; xy += x * y; score += prob[p];
      for (let j = Math.max(0, y - 1); j <= Math.min(h - 1, y + 1); j++) {
        for (let i = Math.max(0, x - 1); i <= Math.min(w - 1, x + 1); i++) {
          const k = j * w + i;
          if (!seen[k] && prob[k] > 0.3) {
            seen[k] = 1;
            queue[n++] = k;
          }
        }
      }
    }
    if (n < 9 || score / n < 0.6) continue;
    const angle = 0.5 * Math.atan2(2 * (xy - sx * sy / n), xx - yy - (sx * sx - sy * sy) / n);
    const theta = ((angle + Math.PI * 0.75) % (Math.PI / 2)) - Math.PI / 4;
    const c = Math.cos(theta), s = Math.sin(theta);
    let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity;
    for (let j = 0; j < n; j++) {
      const p = queue[j], x = p % w, y = Math.floor(p / w);
      const u = x * c + y * s, v = -x * s + y * c;
      l = Math.min(l, u); t = Math.min(t, v); r = Math.max(r, u); b = Math.max(b, v);
    }
    const a = r - l + 1, d = b - t + 1;
    if (Math.min(a, d) < 3) continue;
    const pad = 1.5 * a * d / (2 * (a + d));
    out.push(rect(l - pad, t - pad, r + pad, b + pad).map(([u, v]) => [
      Math.max(0, Math.min(width, (u * c - v * s) * width / w)),
      Math.max(0, Math.min(height, (u * s + v * c) * height / h)),
    ]) as Quad);
  }
  return out;
}

export function ctc(logits: Float32Array, steps: number, alphabet: string[]): [string, number][] {
  const classes = logits.length / steps;
  if (classes !== alphabet.length) throw new Error("mismatched OCR alphabet");
  const out: [string, number][] = [];
  let prev = 0;
  for (let i = 0; i < steps; i++) {
    let best = 0;
    for (let k = 1; k < classes; k++) {
      if (logits[i * classes + k] > logits[i * classes + best]) best = k;
    }
    if (best && best !== prev) out.push([alphabet[best], i]);
    prev = best;
  }
  return out;
}

const mix = (a: Point, b: Point, p: number): Point => [a[0] + (b[0] - a[0]) * p, a[1] + (b[1] - a[1]) * p];

export function words(quad: Quad, events: [string, number][], active: number): Word[] {
  const text = events.map(([ch]) => ch).join("").trim();
  const toks = text.split(/\s+/);
  const [a, b, c, d] = quad;
  if (toks.length < 2 || length(a, d) > 1.5 * length(a, b)) return [{ quad, text }];
  const cuts = [0];
  events.forEach(([ch, i], j) => {
    if (ch === " " && j > 0 && j < events.length - 1 && events[j - 1][0] !== " " && events[j + 1][0] !== " ") {
      cuts.push(Math.min(1, (i + 0.5) / active));
    }
  });
  const fractions = cuts.length === toks.length && cuts[cuts.length - 1] < 1
    ? [...cuts, 1]
    : Array.from({ length: toks.length + 1 }, (_, i) => i / toks.length);
  return toks.map((tok, i) => {
    const l = fractions[i], r = fractions[i + 1];
    return { text: tok, quad: [mix(a, b, l), mix(a, b, r), mix(d, c, r), mix(d, c, l)] };
  });
}

export function layout(regions: Word[]) {
  const rows: { y: number; h: number; words: Word[] }[] = [];
  for (const word of regions.filter((r) => r.text).sort((a, b) => center(a, 1) - center(b, 1))) {
    const y = center(word, 1), h = length(word.quad[0], word.quad[3]);
    const row = rows.find((r) => Math.abs(y - r.y) < 0.5 * Math.min(h, r.h));
    if (row) row.words.push(word);
    else rows.push({ y, h, words: [word] });
  }
  const lines = rows.flatMap(({ words: ws }) => {
    const groups: Word[][] = [];
    for (const word of ws.sort((a, b) => center(a, 0) - center(b, 0))) {
      const group = groups.at(-1);
      const last = group?.at(-1);
      if (group && last && word.quad[0][0] - last.quad[1][0] < 2.5 * length(last.quad[0], last.quad[3])) {
        group.push(word);
      } else groups.push([word]);
    }
    return groups.map((group): Word => {
      const [a, , , d] = group[0].quad;
      const [, b, c] = group[group.length - 1].quad;
      return { text: group.map((word) => word.text).join(" "), quad: [a, b, c, d] };
    });
  });
  const blocks: { quad: Quad; text: string; last: Word }[] = [];
  for (const line of lines) {
    const [a, b, c, d] = line.quad;
    const h = length(a, d);
    const neighbor = blocks.find(({ last }) => {
      const [p, q, , s] = last.quad;
      const prevH = length(p, s);
      const gap = a[1] - s[1];
      const overlap = Math.min(b[0], q[0]) - Math.max(a[0], p[0]);
      return gap > -0.3 * prevH && gap < 0.95 * prevH &&
        h > 0.58 * prevH && h < 1.7 * prevH &&
        overlap > 0.6 * Math.min(b[0] - a[0], q[0] - p[0]);
    });
    if (neighbor) {
      const pts = [...neighbor.quad, a, b, c, d];
      const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
      neighbor.quad = rect(Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys));
      neighbor.text += ` ${line.text}`;
      neighbor.last = line;
    } else {
      blocks.push({ ...line, last: line });
    }
  }
  return blocks.map(({ quad, text }) => ({ quad, text }));
}
