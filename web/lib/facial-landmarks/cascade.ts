import type { Box } from "./geometry";

type Rect = [number, number, number, number, number];
type Stump = [number, number, number, number];
type Stage = [number, Stump[]];
export type Cascade = { rects: Rect[][]; stages: Stage[] };

type Window = [number, number, number];

function group(windows: Window[]): Box[] {
  const parents = windows.map((_, i) => i);
  function root(i: number) {
    while (parents[i] !== i) {
      parents[i] = parents[parents[i]];
      i = parents[i];
    }
    return i;
  }
  windows.forEach(([x, y, s], i) => {
    for (let j = 0; j < i; j++) {
      const [u, v, t] = windows[j];
      const d = Math.min(s, t) * 0.2;
      if (Math.abs(x - u) <= d && Math.abs(y - v) <= d
          && Math.abs(x + s - u - t) <= d && Math.abs(y + s - v - t) <= d) parents[root(j)] = root(i);
    }
  });
  const counts = new Map<number, [number, number, number, number]>();
  windows.forEach(([x, y, s], i) => {
    const r = root(i);
    const sum = counts.get(r) ?? [0, 0, 0, 0];
    counts.set(r, [sum[0] + x, sum[1] + y, sum[2] + s, sum[3] + 1]);
  });
  const clusters = [...counts.values()].filter(([, , , n]) => n > 3)
    .map(([x, y, s, n]) => [Math.round(x / n), Math.round(y / n), Math.round(s / n), n]);
  return clusters.filter(([x, y, s, n], i) => !clusters.some(([u, v, t, m], j) => {
    const pad = Math.round(t * 0.2);
    return i !== j && x >= u - pad && y >= v - pad && x + s <= u + t + pad
      && y + s <= v + t + pad && (m > Math.max(3, n) || n < 3);
  })).map(([x, y, s]) => [x, y, x + s, y + s]);
}

export function detectEyes(model: Cascade, crop: OffscreenCanvas): Box[] {
  const h = Math.round(crop.height * 0.68);
  const resized = new OffscreenCanvas(crop.width, h);
  const ctx = resized.getContext("2d", { willReadFrequently: true })!;
  const windows: Window[] = [];
  for (let scale = 1; Math.round(20 * scale) <= h; scale *= 1.1) {
    const w = Math.round(crop.width / scale);
    const height = Math.round(h / scale);
    const stride = w + 1;
    ctx.drawImage(crop, 0, 0, crop.width, h, 0, 0, w, height);
    const rgba = ctx.getImageData(0, 0, w, height).data;
    const sum = new Float64Array(stride * (height + 1));
    const sq = new Float64Array(sum.length);
    for (let y = 0; y < height; y++) {
      let row = 0;
      let rowSq = 0;
      for (let x = 0; x < w; x++) {
        const k = (y * w + x) * 4;
        const v = Math.round(0.299 * rgba[k] + 0.587 * rgba[k + 1] + 0.114 * rgba[k + 2]);
        row += v;
        rowSq += v * v;
        const i = y * stride + x + 1;
        sum[i + stride] = sum[i] + row;
        sq[i + stride] = sq[i] + rowSq;
      }
    }
    const box = (table: Float64Array, a: number, dx: number, dy: number) =>
      table[a] - table[a + dx] - table[a + dy] + table[a + dx + dy];
    const feats = model.rects.map((rs) => rs.map(([x, y, fw, fh, weight]) =>
      [y * stride + x, fw, fh * stride, weight]));
    const step = scale >= 2 ? 1 : 2;
    for (let y = 0; y <= height - 20; y += step) {
      scan: for (let x = 0; x <= w - 20; x += step) {
        const off = y * stride + x;
        const inner = off + stride + 1;
        const area = 18 * 18;
        const vals = box(sum, inner, 18, 18 * stride);
        const normal = Math.sqrt(Math.max(0, area * box(sq, inner, 18, 18 * stride) - vals * vals));
        if (normal <= area * 10) continue;
        for (const [cut, trees] of model.stages) {
          let score = 0;
          for (const [idx, t, low, high] of trees) {
            let response = 0;
            for (const [a, dx, dy, weight] of feats[idx]) response += weight * box(sum, off + a, dx, dy);
            score += response < t * normal ? low : high;
          }
          if (score < cut - 1e-5) continue scan;
        }
        windows.push([Math.round(x * scale), Math.round(y * scale), Math.round(20 * scale)]);
      }
    }
  }
  return group(windows);
}
